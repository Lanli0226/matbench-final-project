"""Round-3 post-test analyses that read saved predictions only (no training).

stage-c       Turn a published fold delivery (runs/mp-gap-neural/fold_k) into the run-folder layout
              evaluate_mp_gap_test.py reads, after checking every file against the manifest hashes.
narrow-gap    Nonmetals predicted as metal (probability > 0.5), grouped by true band gap, with the
              same bins and denominators as the round-1 diagnostic (reports/06-four-task-results.md).
              MP rows are joined to the MP gap labels by row number; experimental rows are joined
              to matbench_expt_gap by formula, as in round 1.
expt-top10    Experimental-gap shortlist: per fold, ceil(10% of test rows) highest predictions
              (ties broken by ID) and how many have a true gap > 3 eV, as in round 2.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEEDS = ("5910", "5911", "5912")
BINS = (("0 < gap <= 0.5 eV", 0.0, 0.5), ("0.5 < gap <= 3 eV", 0.5, 3.0), ("gap > 3 eV", 3.0, np.inf))
EXPT_SHA = {
    "gap": "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2",
    "metal": "8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887",
}


def verified_bytes(path, expected):
    """File bytes matching the manifest hash. A Windows checkout with core.autocrlf rewrites
    the JSON files with CRLF endings; the published (LF) bytes are restored and re-checked."""
    data = Path(path).read_bytes()
    for candidate in (data, data.replace(bytes([13, 10]), bytes([10]))):  # CRLF -> LF
        if hashlib.sha256(candidate).hexdigest() == expected:
            return candidate
    raise ValueError(f"Hash mismatch: {path}")


def stage_c(delivery, view):
    manifest = json.loads((delivery / "manifest.json").read_text())
    view.mkdir(parents=True, exist_ok=False)
    for model, info in manifest["models"].items():
        selection = verified_bytes(delivery / info["selection_file"], info["selection_sha256"])
        if json.loads(selection)["learning_rate"] != info["learning_rate"]:
            raise ValueError(f"Learning rate differs between manifest and {model} selection")
        (view / f"{model}-selection.json").write_bytes(selection)
        for seed, files in info["seeds"].items():
            target = view / f"lr-{info['learning_rate']:g}" / f"seed-{seed}" / model
            target.mkdir(parents=True)
            for key in ("weights", "metrics"):
                source = delivery / files[f"{key}_file"]
                (target / source.name).write_bytes(verified_bytes(source, files[f"{key}_sha256"]))
            metrics = json.loads((target / "metrics.json").read_text())
            if metrics["best_weights"] != Path(files["weights_file"]).name:
                raise ValueError(f"metrics.json names other weights: {target}")
    print(json.dumps(dict(staged=str(view), fold=manifest["fold"],
                          input_sha256=manifest["training_input"]["sha256"],
                          models={m: i["learning_rate"] for m, i in manifest["models"].items()})))


def read_predictions(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def number(material_id):
    return int(material_id.rsplit("-", 1)[1])


def official_rows(path, key):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != EXPT_SHA[key]:
        raise ValueError(f"Unexpected dataset version: {path}")
    table = json.loads(gzip.decompress(content))
    return table["data"]


def narrow_gap(metal_csvs, gap_lookup, matched_only=False):
    """gap_lookup: material_id -> true gap (eV). Returns rates per model, seed, and ensemble.

    matched_only keeps rows that have a true gap (experimental formulas found in expt_gap)."""
    by_model = {}
    for path in metal_csvs:
        model = "cgcnn" if "cgcnn" in Path(path).name else "transformer"
        by_model.setdefault(model, []).append(path)
    result = {}
    for model, paths in sorted(by_model.items()):
        rows = read_predictions(paths)
        total = len(rows)
        if matched_only:
            rows = [r for r in rows if r["material_id"] in gap_lookup]
        ids = [r["material_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Repeated material in {model} predictions")
        gap = np.array([gap_lookup[i] for i in ids])
        metal = np.array([float(r["y_true"]) > 0.5 for r in rows])
        if np.any(metal != (gap == 0)):
            raise ValueError("Metal labels disagree with zero gap")
        out = dict(materials=len(rows), rows_without_true_gap=total - len(rows), folds=sorted({int(r["fold"]) for r in rows}), bins={})
        scores = {s: np.array([float(r[f"seed_{s}"]) for r in rows]) for s in SEEDS}
        scores["ensemble"] = np.array([float(r["ensemble"]) for r in rows])
        for label, lo, hi in BINS:
            group = ~metal & (gap > lo) & (gap <= hi)
            counts = {k: int(np.sum(v[group] > 0.5)) for k, v in scores.items()}
            rates = [counts[s] / group.sum() for s in SEEDS]
            out["bins"][label] = dict(nonmetals=int(group.sum()), predicted_metal=counts,
                                      rate_seed_mean=float(np.mean(rates)),
                                      rate_seed_sd=float(np.std(rates, ddof=1)),
                                      rate_ensemble=counts["ensemble"] / int(group.sum()))
        recall = [float(np.mean(scores[s][metal] > 0.5)) for s in SEEDS]
        out["metal_recall_seed_mean"] = float(np.mean(recall))
        out["metal_recall_ensemble"] = float(np.mean(scores["ensemble"][metal] > 0.5))
        result[model] = out
    return result


def mp_gap_lookup(gap_npz):
    with np.load(gap_npz, allow_pickle=False) as d:
        return {f"mb-mp-is-metal-{int(i):06d}": float(y) for i, y in zip(d["ids"], d["y"])}


def expt_gap_lookup(gap_raw, metal_raw):
    gap = dict(official_rows(gap_raw, "gap"))
    metal = official_rows(metal_raw, "metal")
    lookup = {}
    for n, (formula, _) in enumerate(metal, 1):
        if formula in gap:
            lookup[f"mb-expt-is-metal-{n:04d}"] = float(gap[formula])
    return lookup


def expt_top10(csvs):
    rows = read_predictions(csvs)
    columns = [*(f"seed_{s}" for s in SEEDS), "ensemble"]
    folds = sorted({int(r["fold"]) for r in rows})
    per_fold, totals = [], {c: 0 for c in columns}
    for k in folds:
        part = [r for r in rows if int(r["fold"]) == k]
        ids = np.array([r["material_id"] for r in part])
        truth = np.array([float(r["y_true"]) for r in part])
        slots = math.ceil(len(part) * 0.10)
        entry = dict(fold=k, test_rows=len(part), wide=int(np.sum(truth > 3)), slots=slots)
        for c in columns:
            score = np.array([float(r[c]) for r in part])
            order = np.lexsort((ids, -score))
            entry[f"hits_{c}"] = int(np.sum(truth[order[:slots]] > 3))
            totals[c] += entry[f"hits_{c}"]
        per_fold.append(entry)
    seeds = [totals[f"seed_{s}"] for s in SEEDS]
    return dict(folds=per_fold, slots=sum(e["slots"] for e in per_fold),
                wide=sum(e["wide"] for e in per_fold), hits=totals,
                hits_seed_mean=float(np.mean(seeds)), hits_seed_sd=float(np.std(seeds, ddof=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    s = sub.add_parser("stage-c")
    s.add_argument("delivery", type=Path)
    s.add_argument("view", type=Path)
    n = sub.add_parser("narrow-gap")
    n.add_argument("output", type=Path)
    n.add_argument("--mp-csv", nargs="+", required=True, help="mp_is_metal prediction CSVs (all folds)")
    n.add_argument("--mp-gap-npz", type=Path, required=True, help="MP gap test_all.npz (labels)")
    n.add_argument("--expt-csv", nargs="*", default=[], help="expt_is_metal prediction CSVs")
    n.add_argument("--expt-gap-raw", type=Path)
    n.add_argument("--expt-metal-raw", type=Path)
    t = sub.add_parser("expt-top10")
    t.add_argument("output", type=Path)
    t.add_argument("--csv", nargs="+", required=True, help="expt_gap prediction CSVs (all folds)")
    args = parser.parse_args()
    if args.step == "stage-c":
        stage_c(args.delivery, args.view)
        return
    if args.step == "narrow-gap":
        report = dict(mp=narrow_gap(args.mp_csv, mp_gap_lookup(args.mp_gap_npz)))
        if args.expt_csv:
            lookup = expt_gap_lookup(args.expt_gap_raw, args.expt_metal_raw)
            report["expt"] = narrow_gap(args.expt_csv, lookup, matched_only=True)
    else:
        report = expt_top10(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))



if __name__ == "__main__":
    main()
