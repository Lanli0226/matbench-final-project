"""Train paired band-gap screening models on the five official Matbench folds."""

import argparse
import csv
import hashlib
import json
import math
import platform
import signal
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from audit_band_gaps import ROOT, official_rows


GAP_HASH = "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2"
SPLITS_PATH = ROOT / "matbench/matbench_v0.1_validation.json"
SPLITS_HASH = "94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d"
COMMON = dict(max_iter=150, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=20,
              early_stopping=False, random_state=5910)
THRESHOLD_EV = 3.0
SHORTLIST_FRACTION = 0.10


def load_inputs(data_path, features_path):
    rows = official_rows(data_path, GAP_HASH)
    ids = np.array([f"mb-expt-gap-{i:04d}" for i in range(1, len(rows) + 1)])
    formulas = np.array([formula for formula, _ in rows])
    targets = np.array([gap for _, gap in rows], dtype=float)
    with np.load(features_path, allow_pickle=False) as archive:
        feature_ids = archive["ids"]
        features = archive["features"]
        names = archive["feature_names"]
    if feature_ids.ndim != 1 or feature_ids.dtype.kind != "U":
        raise ValueError("Feature IDs must be a one-dimensional Unicode string array")
    if len(feature_ids) != len(ids) or set(feature_ids) != set(ids):
        raise ValueError("Feature rows must cover each official material ID exactly once")
    if names.ndim != 1 or names.dtype.kind != "U" or len(names) == 0 or len(set(names)) != len(names):
        raise ValueError("Expected distinct feature names")
    if features.shape != (len(feature_ids), len(names)) or features.dtype.kind not in "fiu":
        raise ValueError("Features must be a numeric matrix indexed by material ID and feature name")
    if np.isinf(features).any():
        raise ValueError("Feature matrix contains infinite values")
    feature_row = {material_id: i for i, material_id in enumerate(feature_ids)}
    features = features[[feature_row[material_id] for material_id in ids]]

    split_bytes = SPLITS_PATH.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != SPLITS_HASH:
        raise ValueError("Unexpected version of the Matbench official folds")
    splits = json.loads(split_bytes)["splits"]["matbench_expt_gap"]
    if set(splits) != {f"fold_{i}" for i in range(5)}:
        raise ValueError("Expected five official folds")
    positions = {material_id: i for i, material_id in enumerate(ids)}
    tested = set()
    indices = {}
    for fold, split in sorted(splits.items()):
        train, test = split["train"], split["test"]
        if len(train) + len(test) != len(ids) or set(train) | set(test) != positions.keys():
            raise ValueError(f"{fold} does not partition the official data")
        if tested.intersection(test):
            raise ValueError(f"Repeated test materials in {fold}")
        tested.update(test)
        indices[fold] = ([positions[i] for i in train], [positions[i] for i in test])
    if tested != positions.keys():
        raise ValueError("Each official material must be held out exactly once")
    return ids, formulas, features, targets, indices


def ranks(scores, ids):
    if not np.isfinite(scores).all():
        raise ValueError("Model produced a nonfinite score")
    order = np.lexsort((ids, -scores))
    rank = np.empty(len(scores), dtype=int)
    rank[order] = np.arange(1, len(scores) + 1)
    return rank


def run_fold(fold, train, test, ids, formulas, features, targets, output, log):
    x_train, x_test = features[train], features[test]
    y_train = targets[train]
    scores = {}
    ranking = {}
    regress = HistGradientBoostingRegressor(loss="squared_error", **COMMON)
    classify = HistGradientBoostingClassifier(loss="log_loss", **COMMON)
    for name, estimator, labels in (("A", regress, y_train), ("B", classify, y_train > THRESHOLD_EV)):
        log("fit_started", fold=fold, model=name, training_rows=len(train), test_rows=len(test))
        started = perf_counter()
        estimator.fit(x_train, labels)
        log("fit_finished", fold=fold, model=name, seconds=round(perf_counter() - started, 3),
            iterations=int(estimator.n_iter_))
        scores[name] = estimator.predict(x_test) if name == "A" else estimator.predict_proba(x_test)[:, 1]
        ranking[name] = ranks(scores[name], ids[test])

    # Both candidate lists are fixed before test labels are used for scoring.
    truth = targets[test]
    wide = truth > THRESHOLD_EV
    slots = math.ceil(len(test) * SHORTLIST_FRACTION)
    hits = {name: int(np.sum(wide & (rank <= slots))) for name, rank in ranking.items()}
    metrics = dict(fold=fold, test_rows=len(test), wide=int(wide.sum()), slots=slots,
                   hits_A=hits["A"], hits_B=hits["B"], difference_B_minus_A=hits["B"] - hits["A"],
                   mae_A_eV=float(np.mean(np.abs(scores["A"] - truth))))
    for name in hits:
        metrics[f"precision_{name}"] = hits[name] / slots
        metrics[f"recall_{name}"] = hits[name] / metrics["wide"]

    pending = output / f".{fold}.partial"
    pending.mkdir()
    (pending / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (pending / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "formula", "gap_eV", "predicted_gap_A_eV", "probability_wide_B",
                         "rank_A", "rank_B"])
        writer.writerows(zip(ids[test], formulas[test], truth, scores["A"], scores["B"],
                             ranking["A"], ranking["B"]))
    pending.rename(output / fold)
    log("fold_completed", **metrics)
    return metrics


def main(data_path, features_path, output):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "events.jsonl").open("x", encoding="utf-8", buffering=1) as events:
        def log(event, **details):
            message = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **details)
            line = json.dumps(message, allow_nan=False)
            print(line, file=events, flush=True)
            print(line, flush=True)

        try:
            log("run_started", python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, threshold_eV=THRESHOLD_EV, fraction=SHORTLIST_FRACTION,
                parameters=COMMON, loss_A="squared_error", loss_B="log_loss", threads=1,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            ids, formulas, features, targets, folds = load_inputs(data_path, features_path)
            log("inputs_validated", samples=len(ids), features=features.shape[1], data_sha256=GAP_HASH,
                features_sha256=hashlib.sha256(features_path.read_bytes()).hexdigest(),
                folds_sha256=SPLITS_HASH)
            results = []
            with threadpool_limits(limits=1):
                for fold, (train, test) in folds.items():
                    results.append(run_fold(fold, train, test, ids, formulas, features, targets, output, log))
            totals = {field: sum(r[field] for r in results)
                      for field in ("test_rows", "wide", "slots", "hits_A", "hits_B", "difference_B_minus_A")}
            for name in ("A", "B"):
                totals[f"precision_{name}"] = totals[f"hits_{name}"] / totals["slots"]
                totals[f"recall_{name}"] = totals[f"hits_{name}"] / totals["wide"]
            totals["mean_fold_mae_A_eV"] = float(np.mean([r["mae_A_eV"] for r in results]))
            pending = output / ".summary.json.partial"
            pending.write_text(json.dumps({"folds": results, "totals": totals}, indent=2) + "\n")
            pending.replace(output / "summary.json")
            log("run_completed", **totals)
        except BaseException as error:
            log("run_failed", error_type=type(error).__name__, reason=str(error))
            raise


def interrupted(signum, frame):
    raise SystemExit(f"Received signal {signum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Official matbench_expt_gap.json.gz")
    parser.add_argument("--features", required=True, type=Path, help="Composition feature matrix (.npz)")
    parser.add_argument("--output", required=True, type=Path, help="New directory for this run")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    main(args.data, args.features, args.output)
