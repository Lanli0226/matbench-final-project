"""Build verified issue 19 inputs from the original trent descriptors."""
import argparse
import gzip
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import ijson
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from prepare_mp import COUNT, GAP, GEOMETRY, METAL, SOURCE, sha256, verify_source
from round2_mp import LOCAL, geometry_checks, shell_statistics
from train_screening import SPLITS_HASH, SPLITS_PATH

BASE = "36c0ab09e1c8f5776b8a32712a9c2513fc4c7371"


def official_rows():
    raw = SPLITS_PATH.read_bytes()
    if sha256(SPLITS_PATH) != SPLITS_HASH:
        raise ValueError("Official split file SHA256 mismatch")
    folds = json.loads(raw)["splits"]
    result = {}
    universe = np.arange(COUNT)
    for task in (GAP, METAL):
        name = task.removeprefix("matbench_")
        prefix = "mb-" + name.replace("_", "-") + "-"
        by_id = {f"{prefix}{i+1:06d}": i for i in universe}
        coverage = []
        for i in range(5):
            train, test = (np.array([by_id[v] for v in folds[task][f"fold_{i}"][part]], dtype=np.int32)
                           for part in ("train", "test"))
            np.testing.assert_array_equal(np.sort(np.r_[train, test]), universe)
            result[f"{name}_{i}_train"] = train
            result[f"{name}_{i}_test"] = test
            coverage.extend(test)
        np.testing.assert_array_equal(np.sort(coverage), universe)
    if any(np.array_equal(result[f"mp_gap_{i}_test"], result[f"mp_is_metal_{i}_test"]) for i in range(5)):
        raise ValueError("Expected independent official split orderings")
    return result


def receipt_for(base, preparation):
    observed = json.loads(preparation.read_text(encoding="utf-8"))
    historic = json.loads((PROJECT / "reports/mp-preparation.json").read_text(encoding="utf-8"))
    if observed["structure_pairs_exactly_equal"] != COUNT:
        raise ValueError("Cannot share descriptors unless raw structures are exactly aligned")
    if observed["sources"] != historic["sources"] or observed["validation_sha256"] != SPLITS_HASH:
        raise ValueError("Raw data or splits differ from the pinned trent inputs")
    names, X, targets = None, None, {}
    for task in (GAP, METAL):
        file = base / f"{task}.npz"
        if sha256(file) != observed["outputs"][task]["sha256"]:
            raise ValueError(f"Base archive SHA256 mismatch for {task}")
        prefix = task.replace("matbench_", "mb-").replace("_", "-") + "-"
        with np.load(file, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"], [f"{prefix}{i+1:06d}" for i in range(COUNT)])
            if X is None:
                X, names = a["features"], a["feature_names"].tolist()
            else:
                np.testing.assert_array_equal(X, a["features"])
                np.testing.assert_array_equal(names, a["feature_names"])
            targets[task.removeprefix("matbench_")] = a["targets"]
    if names != historic["feature_names"] or names[-6:] != GEOMETRY or X.shape != (COUNT, 138):
        raise ValueError("Original feature schema changed")
    return X, names, targets, observed, historic


def prepare(data, base, preparation, out):
    started = time.perf_counter()
    geometry_checks()
    X, names, targets, observed, historic = receipt_for(base, preparation)
    raw = data / f"{GAP}.json.gz"
    verify_source(raw, GAP)
    verify_source(data / f"{METAL}.json.gz", METAL)
    local = np.empty((COUNT, len(LOCAL)), dtype=np.float64)
    groups = []
    with gzip.open(raw) as file:
        rows = ijson.items(file, "data.item", use_float=True)
        for i, (expected, (structure, truth)) in enumerate(zip(targets["mp_gap"], rows, strict=True)):
            if expected != truth:
                raise ValueError(f"Official gap mismatch at row {i}")
            lattice = np.ascontiguousarray(structure["lattice"]["matrix"], dtype=float)
            coords = np.asarray([site["abc"] for site in structure["sites"]], dtype=float)
            local[i] = shell_statistics(lattice, coords)
            group = {species["element"] for site in structure["sites"] for species in site["species"]}
            groups.append(",".join(sorted(group)))
            if (i + 1) % 10000 == 0:
                print(f"Local structure features {i + 1}/{COUNT}", flush=True)
    features = np.column_stack((X, local))
    columns = names + LOCAL
    if features.shape != (COUNT, 146) or not np.isfinite(features).all() or len(set(columns)) != 146:
        raise ValueError("Nonfinite or incorrect final feature matrix")
    if min(local[:, 0]) <= 0 or min(local[:, 4]) < 1:
        raise ValueError("Invalid periodic neighborhood")
    if set(np.unique(targets["mp_is_metal"])) != {0, 1} or (targets["mp_gap"] < 0).any():
        raise ValueError("Invalid official labels")
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "features.npz", X=features, feature_names=np.asarray(columns))
    np.savez_compressed(out / "targets.npz", **targets, element_groups=np.asarray(groups))
    np.savez_compressed(out / "folds.npz", **official_rows())
    manifest = dict(
        source_commit=BASE, raw={task: SOURCE[task][1] for task in (GAP, METAL)},
        train_split_authoritative_sha256=SPLITS_HASH, encoding="float64", feature_names=columns,
        missing_values="Fixed Magpie elemental-table imputation; any nonfinite output rejected.",
        representation={"C132": columns[:132], "S146": columns},
        feature_sources={name: sha256(PROJECT / name) for name in ("prepare_mp.py", "round2_mp.py")},
        historical_prepared_sha256={task: historic["outputs"][task]["sha256"] for task in (GAP, METAL)},
        current_prepared_sha256={task: observed["outputs"][task]["sha256"] for task in (GAP, METAL)},
        packages={n: version(n) for n in ("ijson", "matminer", "pymatgen", "numpy")},
        feature_wall_s=observed["elapsed_seconds"] + time.perf_counter() - started,
        files={name: sha256(out / name) for name in ("features.npz", "targets.npz", "folds.npz")},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("source_commit", "files", "feature_wall_s")}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--preparation", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    prepare(args.data, args.base, args.preparation, args.out)
