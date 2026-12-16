"""Prepare official Matbench MP band-gap and metallicity inputs on CPU."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import tempfile
import time

import ijson
from matminer.featurizers.composition import ElementProperty
import numpy as np
from pymatgen.core import Composition

from audit_band_gaps import ROOT


PROJECT = ROOT / "final_project"
COUNT = 106_113
GAP = "matbench_mp_gap"
METAL = "matbench_mp_is_metal"
SOURCE = {
    GAP: ("gap pbe", "58b65746bd88329986ed66031a2ac1369c7c522f7bc9f9081528e07097c2c057"),
    METAL: ("is_metal", "9a028ed5750a4c76ca36e9f3c8d48fe0bf3fb21b76ec2289e58ae7048d527919"),
}
GEOMETRY = ["volume_per_atom_A3", "density_g_cm3", "site_count", "middle_to_shortest_edge",
            "longest_to_shortest_edge", "max_abs_interedge_cosine"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(path, task):
    target, expected_hash = SOURCE[task]
    if sha256(path) != expected_hash:
        raise ValueError(f"Dataset checksum mismatch for {task}")
    indices, columns = [], []
    with gzip.open(path) as stream:
        for prefix, event, value in ijson.parse(stream):
            if prefix == "index.item":
                indices.append(value)
            elif prefix == "columns.item":
                columns.append(value)
            elif prefix == "data" and event == "start_array":
                break
    if indices != list(range(COUNT)) or columns != ["structure", target]:
        raise ValueError(f"Unexpected indices or columns in {task}: {columns}")
    print(f"Verified {task}: {COUNT} ordered indices, columns={columns}, sha256={expected_hash}", flush=True)
    return {"filename": path.name, "sha256": expected_hash, "columns": columns,
            "url": f"https://ml.materialsproject.org/projects/{path.name}",
            "verified_zero_based_index": [0, COUNT - 1]}


def fold_counts(task, ids, targets, validation):
    with validation.open("rb") as stream:
        folds = next(ijson.items(stream, f"splits.{task}"))
    all_ids = set(ids)
    test_seen = set()
    report = {}
    if set(folds) != {f"fold_{i}" for i in range(5)}:
        raise ValueError(f"Expected five folds for {task}")
    target_by_id = dict(zip(ids, targets, strict=True))
    for fold, split in sorted(folds.items()):
        train, test = set(split["train"]), set(split["test"])
        if (train & test or train | test != all_ids or test & test_seen
                or len(train) != len(split["train"]) or len(test) != len(split["test"])):
            raise ValueError(f"Invalid {task} {fold} split")
        test_seen.update(test)
        report[fold] = {"train": len(train), "test": len(test)}
        if task == METAL:
            report[fold]["test_metals"] = sum(bool(target_by_id[i]) for i in test)
    if test_seen != all_ids:
        raise ValueError(f"Incomplete test coverage in {task}")
    return report


def prepare(data_dir, output_dir, report_path):
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    paths = {task: data_dir / f"{task}.json.gz" for task in SOURCE}
    sources = {task: verify_source(path, task) for task, path in paths.items()}
    magpie = ElementProperty.from_preset("magpie", impute_nan=True)
    labels = magpie.feature_labels() + GEOMETRY
    if len(labels) != 138 or len(set(labels)) != len(labels):
        raise ValueError("Unexpected Magpie feature schema")

    @lru_cache(maxsize=16_384)
    def composition_properties(amounts):
        comp = Composition(dict(amounts), strict=True)
        return np.asarray(magpie.featurize(comp)), float(comp.weight)

    matrix = np.empty((COUNT, len(labels)), dtype=np.float64)
    gaps = np.empty(COUNT, dtype=np.float64)
    metals = np.empty(COUNT, dtype=np.bool_)
    mismatches = []
    n = 0
    with gzip.open(paths[GAP]) as g, gzip.open(paths[METAL]) as m:
        # Default decimal parsing keeps equality exact for numeric JSON fields.
        pairs = zip(ijson.items(g, "data.item"), ijson.items(m, "data.item"), strict=True)
        for n, ((structure, gap), (other, is_metal)) in enumerate(pairs, 1):
            if n > COUNT or structure != other:
                raise ValueError(f"MP structures differ or exceed expected length at row {n}")
            if (not isinstance(gap, (Decimal, int)) or isinstance(gap, bool)
                    or not math.isfinite(gap) or gap < 0 or type(is_metal) is not bool):
                raise ValueError(f"Invalid official targets at row {n}")
            gaps[n - 1], metals[n - 1] = float(gap), is_metal
            if (gap == 0) != is_metal:
                mismatches.append(n - 1)
            amounts = Counter()
            sites = structure["sites"]
            for site in sites:
                for specie in site["species"]:
                    amounts[specie["element"]] += specie["occu"]
            # Sort element symbols for a deterministic order across equivalent site permutations.
            key = tuple(sorted((el, float(amount)) for el, amount in amounts.items()))
            descriptor, cell_mass = composition_properties(key)
            lattice = structure["lattice"]
            volume = float(lattice["volume"])
            edges = sorted(float(lattice[x]) for x in ("a", "b", "c"))
            max_cos = max(abs(math.cos(math.radians(lattice[x]))) for x in ("alpha", "beta", "gamma"))
            if not (sites and volume > 0 and edges[0] > 0 and all(value > 0 for _, value in key)):
                raise ValueError(f"Invalid geometry or occupancy at row {n}")
            matrix[n - 1, :-len(GEOMETRY)] = descriptor
            matrix[n - 1, -len(GEOMETRY):] = (
                volume / float(sum(amounts.values())), cell_mass * 1.66053906660 / volume, len(sites),
                edges[1] / edges[0], edges[2] / edges[0], max_cos,
            )
            if n % 10_000 == 0:
                print(f"{n:,}/{COUNT:,} structure pairs verified and featurized ({time.monotonic()-start:.1f}s)",
                      flush=True)
    if n != COUNT or not np.isfinite(matrix).all():
        raise ValueError(f"Unexpected row count or nonfinite MP matrix: {n}")
    cache_stats = composition_properties.cache_info()._asdict()
    composition_properties.cache_clear()
    validation = ROOT / "matbench/matbench_v0.1_validation.json"
    report = {
        "started_utc": started, "rows_per_task": n, "feature_count": len(labels), "feature_names": labels,
        "matminer_preset": "ElementProperty.from_preset('magpie', impute_nan=True), fixed elemental tables",
        "geometry": "Reported lattice volume, lengths, angles, occupancies and number of sites; density uses "
                    "pymatgen elemental masses. Shape ratios and site count depend on the supplied unit cell.",
        "element_property_cache": cache_stats, "structure_pairs_exactly_equal": n, "finite_feature_matrix": True,
        "structure_comparison": "Decoded complete structure dictionaries including sites, species, coordinates, "
                                "lattice and site properties compared by equality before sharing feature rows.",
        "target_agreement": {"metal_vs_zero_gap_mismatches": len(mismatches),
                             "mismatched_zero_based_rows": mismatches, "official_gap_zero_rows": int((gaps == 0).sum()),
                             "official_metal_true_rows": int(metals.sum())},
        "sources": sources, "validation_sha256": sha256(validation),
        "package_versions": {p: version(p) for p in ("ijson", "matminer", "pymatgen", "numpy")},
        "outputs": {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp)
        for task, target in ((GAP, gaps), (METAL, metals)):
            prefix = task.replace("matbench", "mb").replace("_", "-")
            ids = np.array([f"{prefix}-{i:06d}" for i in range(1, n + 1)])
            folds = fold_counts(task, ids, target, validation)
            artifact = staged / f"{task}.npz"
            np.savez_compressed(artifact, features=matrix, ids=ids, targets=target, feature_names=np.asarray(labels))
            report["outputs"][task] = {"filename": artifact.name, "sha256": sha256(artifact), "folds": folds,
                                       "target_source": sources[task]["filename"], "target_dtype": str(target.dtype)}
        for task, info in report["outputs"].items():
            final = output_dir / info["filename"]
            if final.exists() and sha256(final) != info["sha256"]:
                raise FileExistsError(f"Refusing to replace different feature bundle: {final}")
        for info in report["outputs"].values():
            final = output_dir / info["filename"]
            if not final.exists():
                os.link(staged / final.name, final)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = round(time.monotonic() - start, 2)
    with tempfile.NamedTemporaryFile("w", dir=report_path.parent, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, report_path)
    print(f"Published both verified MP bundles and {report_path}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "work/data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "work/four-task-inputs")
    parser.add_argument("--report", type=Path, default=PROJECT / "reports/mp-preparation.json")
    args = parser.parse_args()
    prepare(args.data_dir, args.output_dir, args.report)
