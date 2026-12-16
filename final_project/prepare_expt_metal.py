"""Prepare the experimental metallicity data from official formula/boolean pairs."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

from audit_band_gaps import official_rows
from prepare_features import SPLIT_PATH, integer_stoichiometry


TASK = "matbench_expt_is_metal"
DATA_SHA = "8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887"
SPLIT_SHA = "94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d"


def fold_report(targets, duplicate_groups):
    raw = SPLIT_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA:
        raise ValueError("Unexpected official validation file")
    folds = json.loads(raw)["splits"][TASK]
    if set(folds) != {f"fold_{i}" for i in range(5)}:
        raise ValueError("Expected five folds")
    tested = Counter()
    stats = {}
    for name, split in sorted(folds.items()):
        train = set(split["train"])
        test = set(split["test"])
        if len(train) != len(split["train"]) or len(test) != len(split["test"]):
            raise ValueError(f"Repeated ID in {name}")
        if train & test or train | test != targets.keys():
            raise ValueError(f"Invalid partition in {name}")
        tested.update(test)
        stats[name] = {
            "train_n": len(train),
            "test_n": len(test),
            "train_metal": sum(targets[i] for i in train),
            "test_metal": sum(targets[i] for i in test),
            "test_metal_fraction": sum(targets[i] for i in test) / len(test),
            "shared_train_test_stoichiometries": sorted(
                ratio for ratio, ids in duplicate_groups.items() if train.intersection(ids) and test.intersection(ids)
            ),
        }
    if set(tested) != targets.keys() or any(n != 1 for n in tested.values()):
        raise ValueError("Each official ID must be held out once")
    return stats


def prepare(source, output, manifest):
    rows = official_rows(source, DATA_SHA)
    formulas, values = zip(*rows)
    if len(rows) != 4921 or any(type(v) is not bool for v in values):
        raise ValueError("Expected 4,921 official formula/boolean pairs")
    ids = [f"mb-expt-is-metal-{i:04d}" for i in range(1, len(rows) + 1)]
    extractor = ElementProperty.from_preset("magpie", impute_nan=True)
    labels = extractor.feature_labels()
    if len(labels) != 132 or len(set(labels)) != 132:
        raise ValueError("Unexpected Magpie labels")
    data = np.empty((len(rows), len(labels)), dtype=np.float64)
    grouped = defaultdict(list)
    for i, formula in enumerate(formulas):
        composition = Composition(formula, strict=True)
        data[i] = extractor.featurize(composition)
        grouped[integer_stoichiometry(composition)].append(ids[i])
    if not np.isfinite(data).all():
        raise ValueError("Magpie generated nonfinite values")
    duplicates = {ratio: members for ratio, members in grouped.items() if len(members) > 1}
    targets = dict(zip(ids, values))
    report = {
        "task": TASK,
        "dataset_sha256": DATA_SHA,
        "validation_sha256": SPLIT_SHA,
        "samples": len(rows),
        "n_metal": sum(values),
        "n_nonmetal": len(rows) - sum(values),
        "metal_fraction": sum(values) / len(rows),
        "unique_formulas": len(set(formulas)),
        "unique_stoichiometries": len(grouped),
        "duplicate_stoichiometry_ids": duplicates,
        "conflicting_stoichiometries": sorted(
            ratio for ratio, members in duplicates.items() if len({targets[i] for i in members}) > 1
        ),
        "features": len(labels),
        "nonfinite_features": 0,
        "featurizer": "ElementProperty.from_preset('magpie', impute_nan=True)",
        "packages": {name: version(name) for name in ("matminer", "pymatgen", "numpy")},
        "folds": fold_report(targets, duplicates),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "features.npz"
        np.savez_compressed(bundle, ids=ids, features=data, feature_names=labels, targets=values)
        report["features_npz_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if output.exists() and output.read_bytes() != bundle.read_bytes():
            raise FileExistsError(f"Different prepared data already exists at {output}")
        if manifest.exists() and manifest.read_text() != encoded:
            raise FileExistsError(f"Different preparation manifest already exists at {manifest}")
        bundle.replace(output)
        with tempfile.NamedTemporaryFile(dir=manifest.parent, mode="w", delete=False) as temp_report:
            temp_report.write(encoded)
        Path(temp_report.name).replace(manifest)
    print(f"{TASK}: {len(rows)} rows, {len(labels)} features, {sum(values)} metals; {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output, args.manifest)
