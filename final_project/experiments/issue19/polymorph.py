"""Same-composition polymorph ranking for TabPFN MP gap predictions (post hoc, issue 19).

Reproduces the definition behind runs/neural-results/polymorph-ranking.json (CGCNN 71.7%):
within each official mp_gap test fold, every pair of materials with the same reduced formula;
pairs whose true gaps differ by <= 1e-6 eV (targets carry 4 decimals) are true ties and dropped (95,982 pairs, 11,207 ties,
84,775 valid). A pair is correct when the predicted order matches the true order; a predicted
tie counts as wrong. Raw (unclipped) predictions are used.
"""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

TIE = 1e-6


def formulas(raw):
    from pymatgen.core import Composition

    data = json.loads(gzip.open(raw, "rt", encoding="utf-8").read())["data"]
    out = []
    for structure, _ in data:
        count = Counter()
        for site in structure["sites"]:
            for species in site["species"]:
                count[species["element"]] += species["occu"]
        out.append(Composition(count).reduced_formula)
    return np.array(out), np.array([gap for _, gap in data])


def pairs(rows, key):
    """Index pairs (into rows) of same-formula materials."""
    order = np.argsort(key[rows], kind="stable")
    k = key[rows][order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    ends = np.r_[starts[1:], len(k)]
    left, right = [], []
    for a, b in zip(starts, ends):
        if b - a > 1:
            i, j = np.triu_indices(b - a, 1)
            left.append(order[a:b][i])
            right.append(order[a:b][j])
    return np.concatenate(left), np.concatenate(right)


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["row"]) for r in rows]), np.array([float(r["prediction_raw"]) for r in rows])


def main(raw, runs, out):
    names, gaps = formulas(raw)
    key = np.unique(names, return_inverse=True)[1]
    result = {}
    for view in ("C132", "S146"):
        per_seed, ties, ens, diffs = {}, {}, [], None
        folds = []
        for fold in range(5):
            loaded = [load(Path(run) / "mp_gap" / view / f"fold_{fold}" / "predictions.csv.gz") for _, run in runs]
            rows = loaded[0][0]
            if any(not np.array_equal(rows, l[0]) for l in loaded):
                raise ValueError("Row order differs across seeds")
            i, j = pairs(rows, key)
            truth = gaps[rows[i]] - gaps[rows[j]]
            valid = np.abs(truth) > TIE
            folds.append(dict(i=i[valid], j=j[valid], truth=truth[valid], preds=[l[1] for l in loaded],
                              total=len(i), true_ties=int((~valid).sum())))
        total = sum(f["total"] for f in folds)
        true_ties = sum(f["true_ties"] for f in folds)
        truth = np.concatenate([f["truth"] for f in folds])
        subsets = {"all": np.ones(len(truth), bool), "gap_diff>0.5": np.round(np.abs(truth), 4) > 0.5}  # targets carry 4 decimals
        view_out = dict(pairs_same_comp=total, true_ties=true_ties, valid=len(truth))
        for name, mask in subsets.items():
            accs, tie_rates = [], []
            for s in range(len(runs)):
                d = np.concatenate([f["preds"][s][f["i"]] - f["preds"][s][f["j"]] for f in folds])
                accs.append(float((np.sign(d) == np.sign(truth))[mask].mean()))
                tie_rates.append(float((d == 0)[mask].mean()))
            d = np.concatenate([np.mean(f["preds"], axis=0)[f["i"]] - np.mean(f["preds"], axis=0)[f["j"]] for f in folds])
            view_out[name] = dict(
                n=int(mask.sum()), acc_per_seed=dict(zip([s for s, _ in runs], accs)),
                acc_seed_mean=float(np.mean(accs)), acc_seed_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                tie_rate_seed_mean=float(np.mean(tie_rates)),
                acc_ensemble=float((np.sign(d) == np.sign(truth))[mask].mean()),
                median_true_diff=float(np.median(np.abs(truth[mask]))))
        result[view] = view_out
    out.write_bytes((json.dumps(result, indent=1) + "\n").encode("utf-8"))
    for view, v in result.items():
        print(view, v["valid"], round(v["all"]["acc_seed_mean"], 4), round(v["gap_diff>0.5"]["acc_seed_mean"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="matbench_mp_gap.json.gz")
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("SEED", "RUN_DIR"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.raw, args.run, args.out)
