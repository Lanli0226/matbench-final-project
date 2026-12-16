"""Extended-training experiment for the MP band-gap models (exploratory, added after the
80-epoch test scores were seen).

Rule fixed before running, using validation evidence only: keep each fold's selected learning
rate, continue seeds 5910-5912 from their final 80-epoch checkpoint, allow up to 200 epochs, and
stop after 20 epochs without inner-validation improvement. The original run directory is only
read; everything is written to a new directory, so the locked 80-epoch results stay intact.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch

from prepare_neural_pilot import SPLIT_HASH
from train_mp_gap_fold0 import check_split
from train_neural_pilot import atomic_write, run

SEEDS = (5910, 5911, 5912)


def seed_from_base(base_seed_dir, out_seed_dir, max_epochs, patience):
    """Copy the last 80-epoch checkpoint and its best weights, re-labelled with the new budget."""
    if any(out_seed_dir.glob("checkpoint-*.pt")):
        return "resume"
    last = sorted(base_seed_dir.glob("checkpoint-*.pt"))[-1]
    payload = torch.load(last, map_location="cpu", weights_only=True)
    state = payload["state"]
    state["config"] = dict(state["config"], patience=patience, max_epochs=max_epochs)
    state["extended_from"] = dict(checkpoint=str(last), completed_epochs=state["epoch"],
                                  previous_patience=10, previous_max_epochs=80)
    out_seed_dir.mkdir(parents=True, exist_ok=True)
    best = f"best-epoch-{state['best_epoch']:03d}.pt"
    shutil.copy2(base_seed_dir / best, out_seed_dir / best)
    atomic_write(out_seed_dir / last.name, lambda f: torch.save(payload, f))
    return f"seeded from {last.name} at epoch {state['epoch']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("base", type=Path, help="80-epoch run directory of this fold")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=["transformer", "cgcnn"])
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    check_split(args.data, args.fold)
    torch.set_num_threads(2)
    sel = json.loads((args.base / f"{args.model}-selection.json").read_text())
    if sel["fold"] != args.fold or sel["split_sha256"] != SPLIT_HASH:
        raise ValueError("Selection does not match this fold")
    lr = sel["learning_rate"]
    results = {}
    for seed in SEEDS:
        rel = Path(f"lr-{lr:g}") / f"seed-{seed}"
        note = seed_from_base(args.base / rel / args.model, args.output / rel / args.model,
                              args.max_epochs, args.patience)
        print(f"{args.model} | learning rate {lr:g} | seed {seed} | {note}", flush=True)
        results[seed] = run(args.data, args.output / rel, args.model, args.device,
                            epochs=args.max_epochs, batch_size=64, save_every=100,
                            learning_rate=lr, seed=seed, patience=args.patience)
    summary = dict(model=args.model, fold=args.fold, split_sha256=SPLIT_HASH, learning_rate=lr,
                   rule=dict(max_epochs=args.max_epochs, patience=args.patience,
                             start="final 80-epoch checkpoint", exploratory=True),
                   repeats=results)
    atomic_write(args.output / f"{args.model}-selection.json",
                 lambda f: f.write(json.dumps(summary, indent=2).encode()))


if __name__ == "__main__":
    main()
