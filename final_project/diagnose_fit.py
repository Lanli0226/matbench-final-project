"""Underfit or overfit? Training vs inner-validation error of saved best weights.

The training logs only kept validation metrics. This reloads each run's best weights, switches to
evaluation mode (dropout off) and scores the fold's inner-training and inner-validation rows.
Official test rows are not in the fold files, so nothing here touches the test set.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_neural_pilot import CrystalData, GapModel, roc_auc

SEEDS = (5910, 5911, 5912)


def predict(model, data, rows, kind, device):
    out = []
    with torch.no_grad():
        for group in np.array_split(rows, int(np.ceil(len(rows) / 256))):
            args, _ = data.batch(group, kind, device)
            out.append(model(*args).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", action="append", required=True,
                        help="NAME,MODEL,DATA.npz,RUN_DIR; repeat with the same NAME for more folds")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    report, cache = {}, (None, None)
    for spec in args.case:
        name, kind, path, run_dir = spec.split(",")
        if cache[0] != path:
            cache = (path, CrystalData(path))
        data, run_dir = cache[1], Path(run_dir)
        y, is_val = data.data["y"].astype(np.float64), data.data["is_val"].astype(bool)
        lr = json.loads((run_dir / f"{kind}-selection.json").read_text())["learning_rate"]
        for seed in SEEDS:
            folder = run_dir / f"lr-{lr:g}" / f"seed-{seed}" / kind
            metrics = json.loads((folder / "metrics.json").read_text())
            auc = "best_validation_roc_auc" in metrics
            model = GapModel(kind).to(args.device)
            model.load_state_dict(torch.load(folder / metrics["best_weights"], map_location=args.device,
                                             weights_only=True))
            model.eval()
            p = predict(model, data, np.arange(len(y)), kind, args.device)
            score = (lambda m: roc_auc(y[m], p[m])) if auc else (lambda m: float(np.mean(np.abs(p[m] - y[m]))))
            train, val = score(~is_val), score(is_val)
            recorded = metrics["best_validation_roc_auc" if auc else "best_validation_mae_eV"]
            if abs(val - recorded) > 1e-4:
                raise ValueError(f"{folder}: validation {val} differs from the recorded {recorded}")
            report.setdefault(name, dict(model=kind, metric="roc_auc" if auc else "mae_eV", runs=[]))["runs"].append(
                dict(run=run_dir.as_posix(), seed=seed, train=train, validation=val,
                     best_epoch=metrics["best_epoch"], epochs=len(metrics["history"])))
    for entry in report.values():
        for key in ("train", "validation"):
            entry[f"{key}_mean"] = float(np.mean([r[key] for r in entry["runs"]]))
        print({k: v for k, v in entry.items() if k != "runs"}, len(entry["runs"]))
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
