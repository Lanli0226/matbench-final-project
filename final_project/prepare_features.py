"""Build the formula-only Magpie matrix and audit the official experimental-gap folds."""

import argparse
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

from audit_band_gaps import ROOT, official_rows


GAP_SHA256 = "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2"
SPLIT_PATH = ROOT / "matbench/matbench_v0.1_validation.json"


def integer_stoichiometry(composition):
    """Express the elemental amounts as coprime integers in alphabetical order."""
    amounts = {el: Fraction(str(n)) for el, n in composition.get_el_amt_dict().items()}
    denominator = math.lcm(*(n.denominator for n in amounts.values()))
    counts = {el: int(n * denominator) for el, n in amounts.items()}
    divisor = math.gcd(*counts.values())
    return " ".join(f"{el}:{counts[el] // divisor}" for el in sorted(counts))


def audit_folds(folds, gap_by_id, formula_by_id, duplicate_ratios):
    expected = set(gap_by_id)
    test_counts = Counter()
    reports = {}
    if set(folds) != {f"fold_{i}" for i in range(5)}:
        raise ValueError("Expected the five official folds")
    for fold, split in sorted(folds.items()):
        train, test = set(split["train"]), set(split["test"])
        if len(train) != len(split["train"]) or len(test) != len(split["test"]):
            raise ValueError(f"Duplicate sample ID in {fold}")
        if train & test or train | test != expected:
            raise ValueError(f"Invalid train/test partition in {fold}")
        test_counts.update(test)
        shared = {formula_by_id[i] for i in train} & {formula_by_id[i] for i in test}
        reports[fold] = {
            "n_train": len(train),
            "n_test": len(test),
            "train_gt_3_eV": sum(gap_by_id[i] > 3 for i in train),
            "test_gt_3_eV": sum(gap_by_id[i] > 3 for i in test),
            "train_test_id_overlap": 0,
            "train_test_shared_reduced_formulas": sorted(shared),
            "train_test_shared_stoichiometries": {
                ratio: {"train": sorted(train.intersection(members)), "test": sorted(test.intersection(members))}
                for ratio, members in duplicate_ratios.items()
                if train.intersection(members) and test.intersection(members)
            },
        }
    if set(test_counts) != expected or any(n != 1 for n in test_counts.values()):
        raise ValueError("Every sample must appear in exactly one test fold")
    return reports


def prepare(gap_path, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    rows = official_rows(gap_path, GAP_SHA256)
    if len(rows) != 4604:
        raise ValueError(f"Expected 4604 rows, found {len(rows)}")
    formulas, targets = zip(*rows)
    y = np.asarray(targets, dtype=float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Target contains a nonfinite or negative value")
    ids = [f"mb-expt-gap-{i:04d}" for i in range(1, len(rows) + 1)]
    featurizer = ElementProperty.from_preset("magpie", impute_nan=True)
    labels = featurizer.feature_labels()
    if len(labels) != 132 or len(set(labels)) != len(labels):
        raise ValueError("Expected 132 unique Magpie feature labels")
    features = np.empty((len(rows), len(labels)), dtype=np.float64)
    reduced = []
    ids_by_formula = defaultdict(list)
    ids_by_ratio = defaultdict(list)
    ids_by_features = defaultdict(list)
    for i, (material_id, formula) in enumerate(zip(ids, formulas)):
        try:
            composition = Composition(formula, strict=True)
            features[i] = featurizer.featurize(composition)
            reduced.append(composition.reduced_formula)
            ids_by_ratio[integer_stoichiometry(composition)].append(material_id)
            ids_by_features[features[i].tobytes()].append(material_id)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Cannot featurize {material_id} ({formula!r})") from exc
        ids_by_formula[reduced[-1]].append(material_id)
    if not np.isfinite(features).all():
        row, col = np.argwhere(~np.isfinite(features))[0]
        raise ValueError(f"Nonfinite feature in {ids[row]}: {labels[col]}")

    split_bytes = SPLIT_PATH.read_bytes()
    folds = json.loads(split_bytes)["splits"]["matbench_expt_gap"]
    duplicate_ratios = {key: members for key, members in ids_by_ratio.items() if len(members) > 1}
    fold_report = audit_folds(folds, dict(zip(ids, targets)), dict(zip(ids, reduced)), duplicate_ratios)
    report = {
        "task": "matbench_expt_gap",
        "dataset_sha256": GAP_SHA256,
        "validation_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "packages": {name: version(name) for name in ("matminer", "pymatgen", "numpy")},
        "featurizer": "ElementProperty.from_preset('magpie', impute_nan=True)",
        "imputation": "Fixed Magpie elemental reference table. No sample-based imputation or scaling.",
        "sample_count": len(ids),
        "unique_input_formulas": len(set(formulas)),
        "unique_pymatgen_reduced_formulas": len(ids_by_formula),
        "duplicate_reduced_formula_ids": {f: v for f, v in ids_by_formula.items() if len(v) > 1},
        "unique_stoichiometries": len(ids_by_ratio),
        "duplicate_stoichiometry_ids": duplicate_ratios,
        "unique_bit_identical_feature_rows": len(ids_by_features),
        "bit_identical_feature_id_groups": [v for v in ids_by_features.values() if len(v) > 1],
        "feature_count": len(labels),
        "nonfinite_feature_values": 0,
        "nonfinite_targets": 0,
        "n_zero_eV": int((y == 0).sum()),
        "n_gt_3_eV": int((y > 3).sum()),
        "folds": fold_report,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "features"
        staged.mkdir()
        bundle = staged / "features.npz"
        np.savez_compressed(bundle, ids=np.asarray(ids), features=features, feature_names=np.asarray(labels))
        report["features_npz_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        (staged / "preparation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(output_dir)
    print(f"Saved {features.shape[0]} × {features.shape[1]} features and fold checks to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gap_file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for features.npz and preparation.json")
    args = parser.parse_args()
    prepare(args.gap_file, args.output_dir)
