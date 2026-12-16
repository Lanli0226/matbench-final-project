"""Train a property predictor on each official Matbench fold and export held-out scores."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import signal
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from train_screening import COMMON, SPLITS_HASH, SPLITS_PATH, interrupted


SIZES = {"expt_is_metal": 4921, "mp_gap": 106113, "mp_is_metal": 106113}


def load_inputs(path, task):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            ids, features, names, y = (archive[k] for k in ("ids", "features", "feature_names", "targets"))

    n = SIZES[task]
    if ids.shape != (n,) or ids.dtype.kind != "U" or len(set(ids)) != n:
        raise ValueError(f"Expected {n} distinct material IDs")
    if names.ndim != 1 or len(names) == 0 or len(set(names)) != len(names):
        raise ValueError("Expected distinct feature names")
    if features.shape != (n, len(names)) or features.dtype.kind not in "fiu" or np.isinf(features).any():
        raise ValueError("Invalid feature matrix")
    if y.shape != (n,) or y.dtype.kind not in "bfiu" or not np.isfinite(y).all():
        raise ValueError("Invalid target array")
    if task.endswith("is_metal") and set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary metallicity classes must be present")

    split_bytes = SPLITS_PATH.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != SPLITS_HASH:
        raise ValueError("Official split digest mismatch")
    folds = json.loads(split_bytes)["splits"]["matbench_" + task]
    if set(folds) != {f"fold_{i}" for i in range(5)}:
        raise ValueError("Expected five official folds")
    by_id = {v: i for i, v in enumerate(ids)}
    tested = set()
    indices = {}
    for name, split in sorted(folds.items()):
        train, test = split["train"], split["test"]
        if len(train) + len(test) != n or (set(train) | set(test)) != by_id.keys():
            raise ValueError(f"{name} must partition the official IDs without overlap")
        if tested.intersection(test):
            raise ValueError(f"Overlapping test folds at {name}")
        tested.update(test)
        indices[name] = (np.array([by_id[i] for i in train]), np.array([by_id[i] for i in test]))
    if tested != by_id.keys():
        raise ValueError("Every record must have exactly one test prediction")
    return ids, features, y, indices, digest.hexdigest()


def scores(y, pred, classification):
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")
    if classification:
        if (pred < 0).any() or (pred > 1).any():
            raise ValueError("A metallicity probability must lie in [0, 1]")
        labels = pred > 0.5
        return dict(rocauc=float(roc_auc_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, labels)),
                    f1=float(f1_score(y, labels)), accuracy=float(accuracy_score(y, labels)))
    errors = pred - y
    return dict(mae=float(np.mean(np.abs(errors))), rmse=float(np.sqrt(np.mean(errors**2))))


def main(task, path, output):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "events.jsonl").open("x", encoding="utf-8") as events:
        def log(event, **fields):
            line = json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event,
                                   task="matbench_" + task, **fields), allow_nan=False)
            print(line, file=events, flush=True)
            print(line, flush=True)

        try:
            classification = task.endswith("is_metal")
            loss = "log_loss" if classification else "squared_error"
            estimator = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
            log("run_started", model=estimator.__name__, loss=loss, parameters=COMMON, threads=2,
                python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            ids, features, y, folds, digest = load_inputs(path, task)
            log("inputs_validated", samples=len(ids), features=features.shape[1], prepared_sha256=digest,
                folds_sha256=SPLITS_HASH)
            results = []
            with threadpool_limits(limits=2):
                for fold, (train, test) in folds.items():
                    model = estimator(loss=loss, **COMMON)
                    log("fit_started", fold=fold, training_rows=len(train), test_rows=len(test))
                    started = perf_counter()
                    model.fit(features[train], y[train])
                    log("fit_finished", fold=fold, iterations=int(model.n_iter_), seconds=round(perf_counter() - started, 3))
                    if classification:
                        if list(model.classes_) != [0, 1]:
                            raise ValueError(f"{fold} is missing a training class")
                        pred = model.predict_proba(features[test])[:, 1]
                    else:
                        pred = model.predict(features[test])
                    truth = y[test]
                    metrics = scores(truth, pred, classification)
                    record = {"fold": fold, "training_rows": len(train), "test_rows": len(test), "metrics": metrics}
                    staging = output / f".{fold}.partial"
                    staging.mkdir()
                    with gzip.open(staging / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["id", "target", "prediction"])
                        writer.writerows(zip(ids[test], truth.astype(int) if classification else truth, pred))
                    (staging / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                    staging.rename(output / fold)
                    results.append(record)
                    log("fold_completed", **record)
            values = {k: [r["metrics"][k] for r in results] for k in results[0]["metrics"]}
            means = {k: float(np.mean(v)) for k, v in values.items()}
            stds = {k: float(np.std(v, ddof=0)) for k, v in values.items()}
            summary = dict(task="matbench_" + task, folds=results, means=means, stds=stds)
            pending = output / ".summary.json.partial"
            pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            pending.replace(output / "summary.json")
            log("run_completed", means=means, stds=stds)
        except BaseException as error:
            log("run_failed", error_type=type(error).__name__, reason=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=lambda s: s.removeprefix("matbench_"), choices=SIZES)
    parser.add_argument("--input", required=True, type=Path, help="Prepared property archive (.npz)")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    main(args.task, args.input, args.output)
