"""Train two models on a common MP gap inner split with restartable minibatches."""
import argparse
import hashlib
import json
import math
import os
import pickle
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GapModel(nn.Module):
    def __init__(self, kind, dropout=0.1):
        super().__init__()
        self.kind = kind
        self.element = nn.Embedding(119, 64, padding_idx=0)
        if kind == "cgcnn":
            self.register_buffer("centers", torch.linspace(0, 8, 41))
            self.layers = nn.ModuleList(nn.Linear(169, 128) for _ in range(3))
            self.norms = nn.ModuleList(nn.LayerNorm(64) for _ in range(3))
        else:
            self.fraction = nn.Linear(2, 64)
            self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
                64, 4, 128, dropout=dropout, batch_first=True) for _ in range(2))
        self.head = nn.Sequential(nn.Linear(64, 64), nn.Softplus(), nn.Linear(64, 1))

    def forward(self, z, amount, idx=None, dist=None):
        h = self.element(z)
        if self.kind == "cgcnn":
            edge = torch.exp(-((dist[..., None] - self.centers) / 0.2).square())
            for layer, norm in zip(self.layers, self.norms):
                center = h[:, None].expand(-1, idx.shape[1], -1)
                gate, value = layer(torch.cat((center, h[idx], edge), -1)).chunk(2, -1)
                message = gate.sigmoid() * F.softplus(value) * (dist > 0)[..., None]
                h = F.softplus(h + norm(message.sum(1)))
            # Segments are contiguous per crystal. Pool each crystal independently.
            pooled = torch.stack([part.mean(0) for part in h.split(amount)])
        else:
            mask = z == 0
            enc = torch.stack((amount, amount.clamp_min(1e-8).log()), -1)
            h = h + self.fraction(enc)
            for layer in self.layers:
                h = layer(h, src_key_padding_mask=mask)
            pooled = (h * amount[..., None]).sum(1)
        return self.head(pooled).flatten()


class CrystalData:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.data = {k: data[k] for k in data.files}
        d = self.data
        self.atoms = np.split(d["z"], d["offsets"][1:-1])
        if "amount" in d:  # formula-only tasks store element tokens with atomic fractions
            self.formulas = list(zip(self.atoms, np.split(d["amount"], d["offsets"][1:-1])))
        else:
            self.formulas = [np.unique(z, return_counts=True) for z in self.atoms]

    def batch(self, rows, kind, device):
        d = self.data
        def tensor(a, dtype):
            return torch.as_tensor(a, dtype=dtype, device=device)
        if kind == "transformer":
            width = max(len(self.formulas[i][0]) for i in rows)
            z = np.zeros((len(rows), width), np.int64)
            f = np.zeros(z.shape, np.float32)
            for j, i in enumerate(rows):
                symbols, counts = self.formulas[i]
                z[j, :len(counts)] = symbols
                f[j, :len(counts)] = counts / counts.sum()
            args = tensor(z, torch.long), tensor(f, torch.float32)
        else:
            indices, lengths, counts = [], [], []
            offset = 0
            for i in rows:
                lo, hi = d["offsets"][i:i+2]
                indices.append(d["neighbors"][lo:hi] + offset)
                lengths.append(d["dist"][lo:hi])
                counts.append(int(hi-lo))
                offset += hi-lo
            args = (tensor(np.concatenate([self.atoms[i] for i in rows]), torch.long), counts,
                    tensor(np.concatenate(indices), torch.long), tensor(np.concatenate(lengths), torch.float32))
        return args, tensor(d["y"][rows], torch.float32)


def roc_auc(y, score):
    """Rank-based ROC-AUC with tied scores sharing their average rank."""
    y = np.asarray(y) > 0.5
    order = np.argsort(score, kind="mergesort")
    sorted_score = np.asarray(score)[order]
    ranks = np.empty(len(score))
    edges = np.flatnonzero(np.r_[True, sorted_score[1:] != sorted_score[:-1], True])
    for lo, hi in zip(edges[:-1], edges[1:]):
        ranks[order[lo:hi]] = (lo + hi + 1) / 2
    pos, neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def atomic_write(path, writer):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def run(path, output, kind, device, epochs=3, batch_size=32, save_every=20, *,
        learning_rate=0.001, seed=5910, patience=None, task="regression", schedule=None,
        init_weights=None, dropout=None, weight_decay=None):
    """schedule="cosine" sets epoch e's rate to lr * (1 + cos(pi * e / epochs)) / 2.
    init_weights starts from a saved state dict (transfer learning) instead of random weights."""
    classification = task == "classification"
    best_key = "best_validation_roc_auc" if classification else "best_validation_mae_eV"
    output = Path(output) / kind
    output.mkdir(parents=True, exist_ok=True)
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    signature = dict(input_sha256=digest, model=kind, seed=seed, batch=batch_size, lr=learning_rate,
                     version=1, torch=str(torch.__version__), device=str(device))
    if patience is not None:
        signature.update(version=2, patience=patience, max_epochs=epochs)
    if classification:
        signature.update(task=task)
    if schedule is not None:
        if schedule != "cosine":
            raise ValueError(f"Unknown schedule: {schedule}")
        signature.update(schedule=schedule)
    if init_weights is not None:
        with open(init_weights, "rb") as stream:
            signature.update(init_sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    if dropout is not None:
        if kind != "transformer":
            raise ValueError("dropout only applies to the transformer")
        signature.update(dropout=dropout)
    if weight_decay is not None:
        signature.update(weight_decay=weight_decay)
    data = CrystalData(path)
    val = np.flatnonzero(data.data["is_val"])
    train = np.flatnonzero(~data.data["is_val"])
    torch.manual_seed(seed)
    model = GapModel(kind, 0.1 if dropout is None else dropout).to(device)
    if init_weights is not None:
        model.load_state_dict(torch.load(init_weights, map_location=device, weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                            weight_decay=0.01 if weight_decay is None else weight_decay)
    state = dict(epoch=0, batch=0, history=[], step=0, generation=0, train_seconds=0.,
                 peak_bytes=0, config=signature)
    if patience is not None:
        state.update({best_key: None, "best_epoch": None, "stale_epochs": 0})

    files = sorted(output.glob("checkpoint-*.pt"), reverse=True)
    for file in files:
        try:
            loaded = torch.load(file, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError):
            print("Unreadable checkpoint:", file, flush=True)
            continue
        if loaded["state"]["config"] != signature:
            raise ValueError("Checkpoint settings differ; select a new output folder")
        model.load_state_dict(loaded["model"])
        opt.load_state_dict(loaded["optimizer"])
        state = loaded["state"]
        print("Restored", file.name, "completed steps", state["step"], flush=True)
        break
    else:
        if files:
            raise RuntimeError("No readable checkpoint; preserve the run folder for inspection")

    def save():
        state["generation"] += 1
        target = output / f"checkpoint-{state['generation']:08d}.pt"
        payload = dict(state=state, model=model.state_dict(), optimizer=opt.state_dict())
        atomic_write(target, lambda f: torch.save(payload, f))
        for old in sorted(output.glob("checkpoint-*.pt"))[:-2]:
            old.unlink()

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    for epoch in range(state["epoch"], epochs):
        if patience is not None and state["stale_epochs"] >= patience:
            break
        if schedule == "cosine":
            for group in opt.param_groups:
                group["lr"] = learning_rate * (1 + math.cos(math.pi * epoch / epochs)) / 2
        order = np.random.default_rng(seed + epoch).permutation(train)
        model.train()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for b in range(state["batch"], math.ceil(len(order) / batch_size)):
            start = perf_counter()
            rows = order[b*batch_size:(b+1)*batch_size]
            # The seed belongs to the update, so restarting reproduces dropout.
            torch.manual_seed(seed + state["step"])
            args, y = data.batch(rows, kind, device)
            opt.zero_grad(set_to_none=True)
            out = model(*args)
            loss = F.binary_cross_entropy_with_logits(out, y) if classification else F.l1_loss(out, y)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss")
            loss.backward()
            opt.step()
            sync()
            state["train_seconds"] += perf_counter() - start
            state["step"] += 1
            state["batch"] = b + 1
            if device == "cuda":
                state["peak_bytes"] = max(state["peak_bytes"], torch.cuda.max_memory_allocated())
            if state["step"] % save_every == 0:
                save()
        start = perf_counter()
        model.eval()
        outputs = []
        with torch.no_grad():
            for group in np.array_split(val, math.ceil(len(val) / batch_size)):
                args, _ = data.batch(group, kind, device)
                outputs.append(model(*args).cpu().numpy())
        outputs = np.concatenate(outputs).astype(np.float64)
        target = data.data["y"][val].astype(np.float64)
        if classification:
            metric = dict(validation_roc_auc=roc_auc(target, outputs),
                          validation_bce=float(np.mean(np.logaddexp(0, outputs) - target * outputs)))
        else:
            metric = dict(validation_mae_eV=float(np.mean(np.abs(outputs - target))))
        record = dict(epoch=epoch+1, **metric,
                      train_seconds=round(state["train_seconds"], 3),
                      validation_seconds=round(perf_counter()-start, 3),
                      peak_train_allocated_gpu_bytes=state["peak_bytes"] if device == "cuda" else None)
        state["history"].append(record)
        state.update(epoch=epoch+1, batch=0, train_seconds=0., peak_bytes=0)
        if patience is not None:
            value = record["validation_roc_auc" if classification else "validation_mae_eV"]
            if not math.isfinite(value):
                raise ValueError("Non-finite validation metric")
            best = state[best_key]
            if best is None or (value > best if classification else value < best):
                state.update({best_key: value, "best_epoch": epoch+1, "stale_epochs": 0})
                # Keep per-epoch files so an interruption before checkpointing
                # cannot replace the best weights referenced by the previous state.
                atomic_write(output / f"best-epoch-{epoch+1:03d}.pt",
                             lambda f: torch.save(model.state_dict(), f))
            else:
                state["stale_epochs"] += 1
        save()
        print(kind, record, flush=True)
    result = dict(config=signature, train=len(train), validation=len(val), history=state["history"],
                  hardware=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
                  python=platform.python_version())
    if patience is not None:
        result.update({best_key: state[best_key]},
                      best_epoch=state["best_epoch"],
                      best_weights=f"best-epoch-{state['best_epoch']:03d}.pt",
                      stopped_early=state["stale_epochs"] >= patience and state["epoch"] < epochs)
    atomic_write(output / "metrics.json", lambda f: f.write(json.dumps(result, indent=2).encode()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--model", choices=["transformer", "cgcnn", "both"], default="both")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=5910)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--save-every", type=int, default=20)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.save_every) < 1 or (
        args.patience is not None and args.patience < 1
    ):
        parser.error("epochs, batch size, save interval, and patience must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.seed < 0:
        parser.error("learning rate must be finite and positive, and seed must be nonnegative")
    torch.set_num_threads(2)
    models = ("transformer", "cgcnn") if args.model == "both" else (args.model,)
    for model in models:
        run(args.data, args.output, model, args.device, args.epochs, args.batch_size,
            args.save_every, learning_rate=args.learning_rate, seed=args.seed, patience=args.patience)
