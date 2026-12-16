"""Dropout x weight-decay grid for the overfitting expt_gap transformer, inner validation only.

Spec fixed before the first run (reports/12-regularization.md). Everything except dropout and weight
decay follows the finished runs: each fold's selected learning rate, batch 64, at most 80 epochs,
patience 10, seeds 5910-5912. The default cell (0.1, 0.01) reuses those runs. The official test
folds are never read here.

  train DATA BASE_RUN OUTPUT --fold K   fit the eight new cells of one fold
  summarize OUT.json --start NAME=DATA_PATTERN,BASE_PATTERN,GRID_PATTERN
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diagnose_fit import predict
from train_neural_pilot import CrystalData, GapModel, run
from train_task_fold import check_split

DROPOUTS, DECAYS, SEEDS = (0.1, 0.3, 0.5), (0.01, 0.1, 1.0), (5910, 5911, 5912)
DEFAULT, KIND = (0.1, 0.01), "transformer"
CELLS = [(d, w) for d in DROPOUTS for w in DECAYS]


def name(cell):
    return f"dropout-{cell[0]:g}_wd-{cell[1]:g}"


def train(args):
    check_split(args.data, "matbench_expt_gap", args.fold)
    torch.set_num_threads(2)
    sel = json.loads((args.base / f"{KIND}-selection.json").read_text())
    if sel["fold"] != args.fold:
        raise ValueError("Base run does not match this fold")
    for cell in CELLS:
        if cell == DEFAULT:
            continue
        for seed in SEEDS:
            print(name(cell), "seed", seed, flush=True)
            run(args.data, args.output / name(cell) / f"seed-{seed}", KIND, args.device, epochs=80,
                batch_size=64, save_every=100, learning_rate=sel["learning_rate"], seed=seed, patience=10,
                dropout=cell[0], weight_decay=cell[1])


def summarize(args):
    report = {}
    for spec in args.start:
        start, rest = spec.split("=", 1)
        data_pattern, base_pattern, grid_pattern = rest.split(",")
        val, fit = (np.zeros((len(CELLS), 5, 3)) for _ in range(2))
        for k in range(5):
            data = CrystalData(data_pattern.format(k=k))
            y, is_val = data.data["y"].astype(np.float64), data.data["is_val"].astype(bool)
            base = Path(base_pattern.format(k=k))
            lr = json.loads((base / f"{KIND}-selection.json").read_text())["learning_rate"]
            for c, cell in enumerate(CELLS):
                for j, seed in enumerate(SEEDS):
                    root = base / f"lr-{lr:g}" if cell == DEFAULT else Path(grid_pattern.format(k=k)) / name(cell)
                    folder = root / f"seed-{seed}" / KIND
                    m = json.loads((folder / "metrics.json").read_text())
                    model = GapModel(KIND).to(args.device)
                    model.load_state_dict(torch.load(folder / m["best_weights"], map_location=args.device,
                                                     weights_only=True))
                    model.eval()
                    error = np.abs(predict(model, data, np.arange(len(y)), KIND, args.device) - y)
                    val[c, k, j], fit[c, k, j] = error[is_val].mean(), error[~is_val].mean()
                    if abs(val[c, k, j] - m["best_validation_mae_eV"]) > 1e-4:
                        raise ValueError(f"{folder}: recorded validation score not reproduced")
        base_cell = CELLS.index(DEFAULT)
        cells = []
        for c, cell in enumerate(CELLS):
            diff = val[c] - val[base_cell]
            cells.append(dict(dropout=cell[0], weight_decay=cell[1], train=fit[c].mean(), validation=val[c].mean(),
                              validation_seed_sd=val[c].mean(0).std(ddof=1), gap=(val[c] - fit[c]).mean(),
                              vs_default=diff.mean(), better_pairs=int((diff < 0).sum()),
                              validation_by_fold=val[c].mean(1).tolist()))
        # Choosing the best of nine on the data that scores it is optimistic. Leave one fold out:
        # pick the cell on four folds' validation sets, read its gain on the fifth.
        held = []
        for k in range(5):
            others = [i for i in range(5) if i != k]
            pick = int(np.argmin(val[:, others].mean((1, 2))))
            held.append(dict(fold=k, picked=name(CELLS[pick]),
                             vs_default=(val[pick, k] - val[base_cell, k]).tolist()))
        gains = np.array([h["vs_default"] for h in held])
        report[start] = dict(cells=cells, best=name(CELLS[int(np.argmin(val.mean((1, 2))))]),
                             leave_one_fold_out=dict(folds=held, mean=gains.mean(),
                                                     seed_sd=gains.mean(0).std(ddof=1),
                                                     better_pairs=int((gains < 0).sum())))
        print(start, "best", report[start]["best"], report[start]["leave_one_fold_out"])
        for c in cells:
            print({k: round(v, 4) for k, v in c.items() if k != "validation_by_fold"})
    args.output.write_text(json.dumps(report, indent=2, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("data", type=Path)
    t.add_argument("base", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--fold", type=int, choices=range(5), required=True)
    s = sub.add_parser("summarize")
    s.add_argument("output", type=Path)
    s.add_argument("--start", action="append", required=True)
    for p in (t, s):
        p.add_argument("--device", default="cuda")
    args = parser.parse_args()
    (train if args.command == "train" else summarize)(args)


if __name__ == "__main__":
    main()
