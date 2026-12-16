"""Aggregate independently verified TabPFN runs over model seeds (Amendment 02).

Each run must already pass verify.py. Per seed: five-fold mean. Across seeds: mean and sample SD
(ddof=1), as in the neural results. The seed ensemble averages raw predictions per row, then scores.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

METRIC = {"mp_gap": "mae", "mp_is_metal": "auc"}


def score(task, y, p):
    return float(np.abs(y - np.clip(p, 0, None)).mean()) if task == "mp_gap" else float(roc_auc_score(y, p))


def load(run, task, view, fold):
    with gzip.open(run / task / view / f"fold_{fold}" / "predictions.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["row"]) for r in rows]), np.array([float(r["target"]) for r in rows]),
            np.array([float(r["prediction_raw"]) for r in rows]))


def main(pairs, out):
    seeds = [(int(s), json.loads(Path(r).read_text(encoding="utf-8")), Path(p)) for s, r, p in pairs]
    lines = ["| 任務 | 表示 | " + " | ".join(f"seed {s}" for s, _, _ in seeds) + " | 平均 ± seed SD | seed 集成（平均預測） |",
             "|---|---|" + "---:|" * (len(seeds) + 2)]
    summary = {}
    for task, metric in METRIC.items():
        per_view = {}
        for view in ("C132", "S146"):
            means = [rep["results"][task][view][metric]["mean"] for _, rep, _ in seeds]
            folds = []
            for fold in range(5):
                loaded = [load(run, task, view, fold) for _, _, run in seeds]
                if any(not np.array_equal(loaded[0][0], l[0]) or not np.array_equal(loaded[0][1], l[1]) for l in loaded):
                    raise ValueError(f"Row or target mismatch across seeds: {task} {view} fold {fold}")
                folds.append(score(task, loaded[0][1], np.mean([l[2] for l in loaded], axis=0)))
            per_view[view] = dict(seed_means=means, mean=float(np.mean(means)), seed_sd=float(np.std(means, ddof=1)),
                                  ensemble=float(np.mean(folds)), ensemble_folds=folds)
            v = per_view[view]
            lines.append(f"| {task} {metric.upper()} | {view} | " + " | ".join(f"{m:.4f}" for m in means)
                         + f" | {v['mean']:.4f} ± {v['seed_sd']:.4f} | {v['ensemble']:.4f} |")
        diffs = [rep["results"][task]["S146"][metric]["mean"] - rep["results"][task]["C132"][metric]["mean"]
                 for _, rep, _ in seeds]
        per_view["S146_minus_C132"] = dict(per_seed=diffs, mean=float(np.mean(diffs)), seed_sd=float(np.std(diffs, ddof=1)))
        summary[task] = per_view
    lines.append("")
    for task, metric in METRIC.items():
        d = summary[task]["S146_minus_C132"]
        lines.append(f"- {task} S146 − C132 Δ{metric.upper()}：" + " / ".join(f"{x:+.4f}" for x in d["per_seed"])
                     + f"，平均 {d['mean']:+.4f} ± {d['seed_sd']:.4f}（seed SD）")
    out.with_suffix(".json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    out.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", nargs=3, action="append", required=True, metavar=("SEED", "REPORT", "RUN"),
                        help="seed, verified report.json, run directory; repeat per seed")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if len(args.seed) < 2:
        parser.error("Need at least two seeds")
    main(args.seed, args.out)
