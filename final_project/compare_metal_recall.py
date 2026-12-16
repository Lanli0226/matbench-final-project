"""Compare narrow-gap errors at equal metal recall: round-3 networks vs the round-1 tree.

A fixed 0.5 cut puts each model at a different metal recall, so error rates are not directly
comparable. Here each seed's cut is moved to the tree's recall on the same test materials. The cut
uses test labels, so this is a diagnostic of ranking quality, not a deployable decision rule.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

SEEDS = ("seed_5910", "seed_5911", "seed_5912")


def number(material_id):
    return int(material_id.rsplit("-", 1)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tree", type=Path, required=True, help="runs/matbench_mp_is_metal")
    parser.add_argument("--gap-test", type=Path, required=True, help="mp_gap test_all.npz")
    parser.add_argument("--predictions", type=Path, action="append", required=True, help="directory of CSVs")
    args = parser.parse_args()
    with np.load(args.gap_test, allow_pickle=False) as d:
        gap = dict(zip(d["ids"].astype(int).tolist(), d["y"].astype(float).tolist()))
    tree = {}
    for path in sorted(args.tree.glob("fold_*/predictions.csv.gz")):
        with gzip.open(path, "rt") as stream:
            tree.update((number(r["id"]), float(r["prediction"])) for r in csv.DictReader(stream))
    ids = sorted(gap)
    if set(ids) != set(tree):
        raise ValueError("Tree predictions do not cover the same materials")
    g, t = np.array([gap[i] for i in ids]), np.array([tree[i] for i in ids])
    metal, narrow = g == 0, (g > 0) & (g <= 0.5)
    recall = float(np.mean(t[metal] > 0.5))
    report = dict(materials=len(ids), narrow_nonmetals=int(narrow.sum()),
                  tree=dict(metal_recall=recall, narrow_error=float(np.mean(t[narrow] > 0.5))))
    for kind in ("cgcnn", "transformer"):
        rows = {}
        for folder in args.predictions:
            for path in sorted(folder.glob(f"*{kind}-predictions.csv")):
                with path.open() as stream:
                    rows.update((number(r["material_id"]), r) for r in csv.DictReader(stream))
        if set(rows) != set(ids):
            raise ValueError(f"{kind} predictions do not cover the same materials")
        at_half, matched, recalls = [], [], []
        for seed in SEEDS:
            p = np.array([float(rows[i][seed]) for i in ids])
            at_half.append(float(np.mean(p[narrow] > 0.5)))
            recalls.append(float(np.mean(p[metal] > 0.5)))
            matched.append(float(np.mean(p[narrow] > np.quantile(p[metal], 1 - recall))))
        report[kind] = dict(metal_recall_at_half=np.mean(recalls), narrow_error_at_half=np.mean(at_half),
                            narrow_error_at_tree_recall=np.mean(matched),
                            narrow_error_at_tree_recall_sd=np.std(matched, ddof=1))
    args.output.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
