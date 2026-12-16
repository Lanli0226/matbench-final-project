"""Recalculate the experimental band-gap comparisons from saved Matbench predictions."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]


def official_rows(path, expected_hash):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected dataset version: {path}")
    table = json.loads(gzip.decompress(content))
    assert table["index"] == list(range(len(table["data"])))
    return table["data"]


def main(gap_path, metal_path):
    gap = official_rows(gap_path, "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2")
    metal = official_rows(metal_path, "8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887")
    by_formula, metal_by_formula = dict(gap), dict(metal)
    assert len(by_formula) == len(gap) and len(metal_by_formula) == len(metal)
    shared = by_formula.keys() & metal_by_formula.keys()
    mismatches = sum((by_formula[c] == 0) != metal_by_formula[c] for c in shared)
    print("Shared formulas, inconsistent metal labels:", len(shared), mismatches)
    print("Metal labels among classification-only formulas:",
          Counter(metal_by_formula[c] for c in metal_by_formula.keys() - shared))

    gap_by_id = {f"mb-expt-gap-{i:04d}": row for i, row in enumerate(gap, 1)}
    metal_by_id = {f"mb-expt-is-metal-{i:04d}": row for i, row in enumerate(metal, 1)}
    splits = json.loads((ROOT / "matbench/matbench_v0.1_validation.json").read_text())["splits"]
    gap_folds = splits["matbench_expt_gap"]
    for fold, split in gap_folds.items():
        gap_test = {gap_by_id[i][0] for i in split["test"]}
        metal_train = {metal_by_id[i][0] for i in splits["matbench_expt_is_metal"][fold]["train"]}
        print(f"{fold}: {len(gap_test & metal_train)}/{len(gap_test)} gap test formulas in metal training")

    groups = {
        "zero": lambda y: y == 0,
        "(0, 0.5]": lambda y: 0 < y <= 0.5,
        "(0.5, 3]": lambda y: 0.5 < y <= 3,
        ">3": lambda y: y > 3,
        "positive": lambda y: y > 0,
    }
    for model in ("XStack", "darwin", "modnet_v0.1.12", "rf"):
        path = ROOT / "benchmarks" / f"matbench_v0.1_{model}" / "results.json.gz"
        with gzip.open(path, "rt") as stream:
            results = json.load(stream)["tasks"]["matbench_expt_gap"]["results"]
        errors = {}
        fold_maes = []
        hits = selected = 0
        for fold, split in gap_folds.items():
            record = results[fold]
            pred = record["data"]
            assert set(pred) == set(split["test"]) and errors.keys().isdisjoint(pred)
            signed = {i: p - gap_by_id[i][1] for i, p in pred.items()}
            errors.update(signed)
            fold_mae = mean(abs(e) for e in signed.values())
            assert math.isclose(fold_mae, record["scores"]["mae"], abs_tol=1e-7)
            fold_maes.append(fold_mae)
            k = math.ceil(0.10 * len(pred))
            top = sorted(pred, key=lambda i: (-pred[i], i))[:k]
            hits += sum(gap_by_id[i][1] > 3 for i in top)
            selected += k
        assert errors.keys() == gap_by_id.keys()
        print(f"\n{model} | mean fold MAE {mean(fold_maes):.4f} eV")
        for group, keep in groups.items():
            subset = [e for i, e in errors.items() if keep(gap_by_id[i][1])]
            print(f"  {group}: n={len(subset)}, MAE={mean(abs(e) for e in subset):.4f}, "
                  f"mean signed error={mean(subset):.4f} eV")
        wide = sum(y > 3 for _, y in gap)
        print(f"  shortlist: {hits} hits / {selected} slots / {wide} possible, "
              f"precision={hits/selected:.1%}, recall={hits/wide:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gap_file", type=Path)
    parser.add_argument("metal_file", type=Path)
    args = parser.parse_args()
    main(args.gap_file, args.metal_file)
