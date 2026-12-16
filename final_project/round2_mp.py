"""Run the fixed five-fold MP band-gap feature ablation, with periodic nearest neighbors."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import tempfile
from time import perf_counter

import ijson
import numpy as np
from pymatgen.optimization.neighbors import find_points_in_spheres

from prepare_mp import COUNT, GAP, GEOMETRY, PROJECT, SOURCE, sha256, verify_source
from train_property import load_inputs, main as train_property
from train_screening import COMMON, SPLITS_HASH


LOCAL = [f"{quantity}_{stat}" for quantity in ("nearest_distance_A", "coordination_count")
         for stat in ("minimum", "mean", "std", "maximum")]
SHELL_RATIO = 1.15
PBC = np.ones(3, dtype=np.int64)
BASE = PROJECT / "work/four-task-inputs/matbench_mp_gap.npz"
RAW = PROJECT / "work/data/matbench_mp_gap.json.gz"
PRIOR = PROJECT / "runs/matbench_mp_gap"
WORK = PROJECT / "work/round2-mp"
DEFAULT_RUN = PROJECT / "runs/round2-mp"


def shell_statistics(lattice, fractional):
    """For every site, count all periodic neighbors within 1.15 times its nearest distance."""
    cart = np.ascontiguousarray(fractional @ lattice)
    n = len(cart)
    radius = 3.75
    while True:
        source, target, offsets, distances = find_points_in_spheres(cart, cart, radius, PBC, lattice)
        keep = (source != target) | np.any(offsets != 0, axis=1)
        source, distances = source[keep], distances[keep]
        if np.any(distances < 1e-8):
            raise ValueError("Distinct sites coincide under periodic boundary conditions")
        nearest = np.full(n, np.inf)
        np.minimum.at(nearest, source, distances)
        if np.isfinite(nearest).all() and SHELL_RATIO * nearest.max() + 1e-8 <= radius:
            break
        radius *= 2
    inside = distances <= SHELL_RATIO * nearest[source] + 1e-8
    coordination = np.bincount(source[inside], minlength=n)
    def summarize(values):
        return [values.min(), values.mean(), values.std(ddof=0), values.max()]
    return summarize(nearest) + summarize(coordination)


def geometry_checks():
    lattice = np.eye(3) * 2
    cells = [
        ([[0, 0, 0]], 2.0, 6),
        ([[0, 0, 0], [.5, .5, .5]], np.sqrt(3), 8),
        ([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]], np.sqrt(2), 12),
    ]
    for coords, distance, cn in cells:
        values = shell_statistics(lattice, np.asarray(coords))
        np.testing.assert_allclose(values, [distance, distance, 0, distance, cn, cn, 0, cn], atol=1e-7)
    replicated = shell_statistics(np.diag([4., 2., 2.]), np.array([[0., 0, 0], [.5, 0, 0]]))
    np.testing.assert_allclose(replicated, [2., 2., 0, 2., 6, 6, 0, 6], atol=1e-7)


def prepare(work):
    started = perf_counter()
    geometry_checks()
    verify_source(RAW, GAP)
    ids, base, y, _, digest = load_inputs(BASE, "mp_gap")
    old = json.loads((PROJECT / "reports/mp-preparation.json").read_text())
    if digest != old["outputs"][GAP]["sha256"] or old["sources"][GAP]["sha256"] != SOURCE[GAP][1]:
        raise ValueError("Prior MP inputs differ from preparation manifest")
    with np.load(BASE, allow_pickle=False) as f:
        names = list(f["feature_names"])
    if base.shape != (COUNT, 138) or names[-6:] != GEOMETRY or names != old["feature_names"]:
        raise ValueError("Unexpected prior feature names")
    if not np.array_equal(ids, [f"mb-mp-gap-{i:06d}" for i in range(1, COUNT + 1)]):
        raise ValueError("Prepared features are not in official sample order")
    local = np.empty((COUNT, len(LOCAL)))
    with gzip.open(RAW) as f:
        rows = ijson.items(f, "data.item", use_float=True)
        for i, (expected, (structure, target)) in enumerate(zip(y, rows, strict=True)):
            if expected != target:
                raise ValueError(f"Official band gap mismatch for {ids[i]}")
            lattice = np.ascontiguousarray(structure["lattice"]["matrix"], dtype=float)
            fractional = np.asarray([site["abc"] for site in structure["sites"]], dtype=float)
            local[i] = shell_statistics(lattice, fractional)
            if (i + 1) % 10000 == 0:
                print(f"Periodic neighbor features: {i + 1:,}/{COUNT:,} ({perf_counter()-started:.1f}s)", flush=True)
    if not np.isfinite(local).all() or min(local[:, 0]) <= 0 or min(local[:, 4]) < 1:
        raise ValueError("Invalid local descriptors")
    work.parent.mkdir(parents=True, exist_ok=True)
    if work.exists():
        raise FileExistsError(work)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        report = dict(raw_sha256=SOURCE[GAP][1], base_sha256=digest, rows=len(y),
                      splits_sha256=SPLITS_HASH, shell_ratio=SHELL_RATIO, local_names=LOCAL,
                      analytic_checks=["SC six", "BCC eight", "FCC twelve", "SC doubled cell six"],
                      observed_nearest_distance_range_A=[float(local[:, 0].min()), float(local[:, 3].max())],
                      observed_site_coordination_range=[int(local[:, 4].min()), int(local[:, 7].max())],
                      runner_sha256=sha256(Path(__file__)), prepared={})
        for variant, features, labels in (("composition", base[:, :132], names[:132]),
                                           ("local", np.column_stack((base, local)), names + LOCAL)):
            path = staged / f"{variant}.npz"
            np.savez_compressed(path, ids=ids, targets=y, features=features, feature_names=np.array(labels))
            report["prepared"][variant] = dict(features=len(labels), sha256=sha256(path))
        report["seconds"] = round(perf_counter() - started, 3)
        (staged / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(work)
    print(json.dumps(report, indent=2), flush=True)


def verify(work, output):
    """Independently rebuild errors and paired deltas from aligned held-out predictions."""
    prep = json.loads((work / "preparation.json").read_text())
    ids, base, truth, folds, digest = load_inputs(BASE, "mp_gap")
    if not (sha256(RAW) == prep["raw_sha256"] == SOURCE[GAP][1] and prep["base_sha256"] == digest):
        raise ValueError("Input fingerprint mismatch")
    if prep["rows"] != len(ids) or prep["splits_sha256"] != SPLITS_HASH:
        raise ValueError("Unexpected feature preparation manifest")
    with gzip.open(RAW) as stream:
        raw_y = np.fromiter((row[1] for row in ijson.items(stream, "data.item", use_float=True)), dtype=float)
    np.testing.assert_array_equal(raw_y, truth)
    results = {}
    provenance = {}
    columns = {"composition": 132, "cell": 138, "local": 146}
    for variant, ncols in columns.items():
        folder = PRIOR if variant == "cell" else output / variant
        feature_hash = digest
        if variant != "cell":
            source = work / f"{variant}.npz"
            feature_hash = sha256(source)
            if feature_hash != prep["prepared"][variant]["sha256"]:
                raise ValueError(f"{variant} feature hash mismatch")
            with np.load(source, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ids"], ids)
                np.testing.assert_array_equal(data["targets"], raw_y)
                features = data["features"]
                width = min(ncols, base.shape[1])
                np.testing.assert_array_equal(features[:, :width], base[:, :width])
                if features.shape != (len(ids), ncols) or not np.isfinite(features).all():
                    raise ValueError(f"Invalid {variant} feature shape or values")
                del features
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        start, inputs = events[:2]
        if (start["model"] != "HistGradientBoostingRegressor" or start["loss"] != "squared_error"
                or start["parameters"] != COMMON or start["threads"] != 2 or start["task"] != GAP
                or inputs["prepared_sha256"] != feature_hash or inputs["features"] != ncols
                or inputs["folds_sha256"] != SPLITS_HASH or events[-1]["event"] != "run_completed"):
            raise ValueError(f"Mismatch in recorded {variant} training conditions")
        fits = [e for e in events if e["event"] == "fit_finished"]
        if sorted(e["fold"] for e in fits) != sorted(folds) or any(e["iterations"] != 150 for e in fits):
            raise ValueError(f"Unexpected number of {variant} fits or iterations")
        provenance[variant] = {name: start[name] for name in ("runner_sha256", "sklearn", "numpy", "python")}
        provenance[variant].update(input_sha256=feature_hash, feature_columns=ncols, prediction_sha256={})
        summary = json.loads((folder / "summary.json").read_text())
        results[variant] = {}
        for fold, (_, test) in folds.items():
            file = folder / fold / "predictions.csv.gz"
            provenance[variant]["prediction_sha256"][fold] = sha256(file)
            with gzip.open(file, "rt") as stream:
                records = list(csv.DictReader(stream))
            if [row["id"] for row in records] != list(ids[test]):
                raise ValueError(f"{variant} {fold} IDs differ from official holdout")
            np.testing.assert_array_equal([float(row["target"]) for row in records], raw_y[test])
            pred = np.array([float(row["prediction"]) for row in records])
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite prediction for {variant} in {fold}")
            error = pred - raw_y[test]
            metrics = {"mae": float(np.abs(error).sum() / len(error)),
                       "rmse": float(np.sqrt(np.dot(error, error) / len(error)))}
            saved = json.loads((folder / fold / "metrics.json").read_text())["metrics"]
            np.testing.assert_allclose([metrics[k] for k in metrics], [saved[k] for k in metrics], atol=1e-12, rtol=0)
            results[variant][fold] = metrics
        for metric, value in summary["means"].items():
            np.testing.assert_allclose(value, np.mean([v[metric] for v in results[variant].values()]), atol=1e-12)
    for key in ("runner_sha256", "sklearn", "numpy", "python"):
        if len({entry[key] for entry in provenance.values()}) != 1:
            raise ValueError(f"Training provenance differs for {key}")
    deltas = {}
    for newer, older in (("cell", "composition"), ("local", "cell"), ("local", "composition")):
        values = {f: {m: results[newer][f][m] - results[older][f][m] for m in ("mae", "rmse")} for f in folds}
        deltas[f"{newer}_minus_{older}"] = values
    summary = {}
    for variant, values in {**results, **deltas}.items():
        summary[variant] = {}
        for m in ("mae", "rmse"):
            row = np.array([v[m] for v in values.values()])
            summary[variant][m] = {"mean": float(np.mean(row)), "fold_std_ddof0": float(np.std(row))}
    verification = dict(samples=len(ids), preparation=prep, fixed_parameters=COMMON,
                        sources=provenance, scores_eV=results, paired_differences_eV=deltas,
                        summary_eV=summary, verification_runner_sha256=sha256(Path(__file__)))
    dest = output / "verification.json"
    with tempfile.NamedTemporaryFile("w", dir=output, delete=False) as f:
        json.dump(verification, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(dest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "composition", "local", "verify"])
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.work)
    elif args.stage == "verify":
        verify(args.work, args.output)
    else:
        train_property("mp_gap", args.work / f"{args.stage}.npz", args.output / args.stage)
