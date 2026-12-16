"""Merge the per-material test predictions into one compressed CSV per model.

Every file is checked against the published scores in runs/neural-results before
it is written. Usage:

    python export_predictions.py work [MORE_WORK_DIRS ...]
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SEEDS = ["5910", "5911", "5912"]
# output name -> (source folders under work/, score summaries)
EXPERIMENTS = {
    "mp_gap": (["neural-test-official"], ["test-summary"]),
    "mp_gap-extended": (
        ["neural-test-ext-A", "neural-test-ext-B"],
        ["test-summary-ext-A", "test-summary-ext-B"],
    ),
    "mp_gap-cosine": (["neural-test-cosine"], ["test-summary-cosine"]),
    "mp_gap-constant-distance": (
        ["neural-test-abl-A", "neural-test-abl-B"],
        ["test-summary-abl-A", "test-summary-abl-B"],
    ),
    "mp_gap-fold0-cpu-check": (["neural-test-C"], ["test-summary-C"]),
    "mp_gap-fold2-machine-check": (
        ["neural-test-official-fold2-A"],
        ["test-summary-fold2-A"],
    ),
    "mp_is_metal": (
        ["neural-test-mp_is_metal-A", "neural-test-mp_is_metal-B"],
        ["test-summary-mp_is_metal-A", "test-summary-mp_is_metal-B"],
    ),
    "expt_gap": (["neural-test-expt_gap"], ["test-summary-expt_gap"]),
    "expt_is_metal": (["neural-test-expt_is_metal"], ["test-summary-expt_is_metal"]),
}


def official_id(material_id):
    """Some runs wrote mb-mp-gap-12; the official form is mb-mp-gap-000012."""
    prefix, number = material_id.rsplit("-", 1)
    return f"{prefix}-{int(number):0{6 if '-mp-' in material_id else 4}d}"


def score(frame, column, metal):
    if metal:
        # ROC-AUC from ranks, so tied scores count as half
        positive = frame.y_true == 1
        n_pos, n_neg = positive.sum(), (~positive).sum()
        ranks = frame[column].rank()[positive].sum()
        return (ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return (frame[column] - frame.y_true).abs().mean()


def main(work_dirs):
    out = HERE / "runs/neural-predictions"
    out.mkdir(parents=True, exist_ok=True)
    for name, (folders, summaries) in EXPERIMENTS.items():
        metal = "is_metal" in name
        published = [
            row
            for s in summaries
            for row in json.loads(
                (HERE / f"runs/neural-results/{s}.json").read_text("utf-8")
            )
        ]
        for model in sorted({row["model"] for row in published}):
            parts, worst = [], 0.0
            for row in sorted(published, key=lambda r: r["fold"]):
                if row["model"] != model:
                    continue
                found = {
                    path.name: path
                    for work in work_dirs
                    for folder in folders
                    for path in (Path(work) / folder).glob(
                        f"*fold{row['fold']}-*{model}-predictions.csv"
                    )
                }
                if len(found) != 1:
                    raise SystemExit(f"{name} {model} fold {row['fold']}: {found}")
                part = pd.read_csv(*found.values())
                part["material_id"] = part.material_id.map(official_id)
                if len(part) != row["n_test"] or set(part.fold) != {row["fold"]}:
                    raise SystemExit(f"{name} {model} fold {row['fold']}: wrong rows")
                for seed in SEEDS:
                    old = (
                        row["scores_by_seed"][seed]["roc_auc"]
                        if metal
                        else row["mae_by_seed"][seed]
                    )
                    worst = max(worst, abs(score(part, f"seed_{seed}", metal) - old))
                parts.append(part)
            merged = pd.concat(parts, ignore_index=True)
            if merged.material_id.duplicated().any() or worst > 1e-5:
                raise SystemExit(f"{name} {model}: check failed, difference {worst}")
            target = out / f"{name}-{model}.csv.gz"
            merged.to_csv(
                target,
                index=False,
                float_format="%.6f",
                lineterminator="\n",
                compression={"method": "gzip", "mtime": 0},
            )
            print(
                f"{target.name}: {len(merged)} rows, {len(parts)} folds, "
                f"max score difference {worst:.1e}, {target.stat().st_size / 1e6:.2f} MB"
            )


if __name__ == "__main__":
    main(sys.argv[1:] or [HERE / "work"])
