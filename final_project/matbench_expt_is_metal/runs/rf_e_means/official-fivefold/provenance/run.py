"""Retrain the fixed RF/Magpie method on all official experimental-metal folds."""

import argparse
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

TASK = "matbench_expt_is_metal"
DATA_SHA = "8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887"
SPLIT_SHA = "94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d"
SEEDS = (5910, 5911, 5912)
HERE = Path(__file__).resolve().parent
TASK_ROOT = HERE.parents[1]
REPO = next(path for path in HERE.parents if (path / ".git").exists())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_data(data_path, split_path):
    if digest(data_path) != DATA_SHA or digest(split_path) != SPLIT_SHA:
        raise ValueError("Official data or fold SHA256 mismatch")
    with gzip.open(data_path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    rows = data["data"]
    if data["columns"] != ["composition", "is_metal"] or len(rows) != 4921:
        raise ValueError("Expected official composition/is_metal dataset")
    if any(not isinstance(f, str) or not f or type(y) is not bool for f, y in rows):
        raise ValueError("Expected formula strings and boolean targets")
    ids = np.array([f"mb-expt-is-metal-{i:04d}" for i in range(1, len(rows) + 1)])
    y = np.array([row[1] for row in rows], dtype=int)
    formulas = [row[0] for row in rows]
    folds = json.loads(split_path.read_text(encoding="utf-8"))["splits"][TASK]
    if set(folds) != {f"fold_{i}" for i in range(5)}:
        raise ValueError("Expected five official folds")
    index = {key: i for i, key in enumerate(ids)}
    tested = set()
    indices = {}
    for fold, split in sorted(folds.items()):
        train, test = split["train"], split["test"]
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise ValueError("Duplicate IDs inside an official partition")
        if set(train) & set(test) or set(train) | set(test) != set(ids):
            raise ValueError("Official train/test partition is invalid")
        if tested & set(test):
            raise ValueError("An official ID occurs in multiple test folds")
        tested.update(test)
        indices[fold] = (np.array([index[k] for k in train]), np.array([index[k] for k in test]))
    if tested != set(ids):
        raise ValueError("Test folds do not cover all official records")
    return ids, formulas, y, indices


def check_features(x, n):
    if x.shape != (n, 132) or not np.isfinite(x).all():
        # shortcut: finite numeric Magpie needs no historical cleaning; port DataCleaner if this fails.
        raise ValueError("Expected 132 finite un-imputed Magpie features per record")


def metrics(y, probability):
    p = np.asarray(probability, dtype=float)
    if p.shape != np.asarray(y).shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid positive-class probabilities")
    hard = p > 0.5
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, hard)),
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, hard)),
        "f1": float(f1_score(y, hard)),
        "confusion_matrix": confusion_matrix(y, hard, labels=[0, 1]).tolist(),
    }


def estimator(seed):
    return RandomForestClassifier(n_estimators=500, criterion="gini", max_features="sqrt", bootstrap=True, random_state=seed, n_jobs=2)


def run(data_path, output):
    output.mkdir(parents=True, exist_ok=False)
    split_path = REPO / "matbench/matbench_v0.1_validation.json"
    reference_path = REPO / "benchmarks/matbench_v0.1_rf/results.json.gz"
    with (output / "events.jsonl").open("x", encoding="utf-8") as events:
        def log(event, **fields):
            item = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
            encoded = json.dumps(item, allow_nan=False)
            print(encoded, file=events, flush=True)
            print(encoded, flush=True)

        ids, formulas, y, folds = load_data(data_path, split_path)
        with gzip.open(reference_path, "rt", encoding="utf-8") as stream:
            reference = json.load(stream)["tasks"][TASK]["results"]
        protocol = {
            "task": TASK, "seeds": SEEDS, "data_sha256": digest(data_path),
            "split_sha256": digest(split_path), "reference_sha256": digest(reference_path),
            "runner_sha256": digest(Path(__file__)), "protocol_sha256": digest(TASK_ROOT / "reports/rf_magpie_protocol.md"),
            "lock_sha256": digest(TASK_ROOT / "uv.lock"), "samples": len(y),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "matminer", "pymatgen", "matplotlib"]},
            "parameters": estimator(SEEDS[0]).get_params(),
            "seed_policy": "All three preregistered seeds reported; no best-seed selection",
            "historical_environment": {"scikit-learn": "0.24.1", "numpy": "1.20.1", "matbench": "0.1.0", "automatminer": "v1.0.3.20191111", "rf_random_state": None},
        }
        save_json(output / "environment.json", protocol)
        snapshots = output / "provenance"
        snapshots.mkdir()
        for source, name in [(Path(__file__), "run.py"), (TASK_ROOT / "reports/rf_magpie_protocol.md", "protocol.md"), (TASK_ROOT / "uv.lock", "uv.lock")]:
            shutil.copy2(source, snapshots / name)
        freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", sys.executable], text=True, encoding="utf-8")
        (output / "environment_freeze.txt").write_text(freeze, encoding="utf-8")
        log("inputs_validated", samples=len(y), metals=int(y.sum()), data_sha256=DATA_SHA, split_sha256=SPLIT_SHA)
        extractor = ElementProperty.from_preset("magpie", impute_nan=False)
        labels = extractor.feature_labels()
        x = np.array([extractor.featurize(Composition(f, strict=True)) for f in formulas], dtype=float)
        check_features(x, len(y))
        if len(set(labels)) != 132:
            raise ValueError("Unexpected Magpie feature names")
        np.savez_compressed(output / "features.npz", ids=ids, x=x, y=y, feature_names=labels)
        log("features_ready", features=132, nonfinite=0, featurizer_impute_nan=False, sha256=digest(output / "features.npz"))
        reference_metrics = {}
        all_metrics = []
        for seed in SEEDS:
            for fold, (train, test) in folds.items():
                folder = output / f"seed_{seed}" / fold
                folder.mkdir(parents=True)
                log("fit_started", seed=seed, fold=fold, train=len(train), test=len(test))
                start = perf_counter()
                model = estimator(seed)
                model.fit(x[train], y[train])
                if list(model.classes_) != [0, 1]:
                    raise ValueError("Unexpected positive-class order")
                p = model.predict_proba(x[test])[:, 1]
                hard = model.predict(x[test])
                if not np.array_equal(hard, p > .5):
                    raise ValueError("Model decisions do not match the fixed probability threshold")
                old = reference[fold]["data"]
                if set(old) != set(ids[test]) or any(type(value) is not bool for value in old.values()):
                    raise ValueError("Historical prediction IDs or hard-label types differ")
                old_hard = np.array([old[k] for k in ids[test]], dtype=int)
                reference_metrics[fold] = {
                    "balanced_accuracy": float(balanced_accuracy_score(y[test], old_hard)),
                    "accuracy": float(accuracy_score(y[test], old_hard)),
                    "f1": float(f1_score(y[test], old_hard)),
                    "roc_auc": None,
                }
                item = dict(seed=seed, fold=fold, n_train=len(train), n_test=len(test), fit_predict_seconds=perf_counter()-start, **metrics(y[test], p))
                predictions = pd.DataFrame({"id": ids[test], "formula": [formulas[i] for i in test], "target": y[test], "probability_metal": p, "prediction": hard, "historical_prediction": old_hard})
                predictions.to_csv(folder / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                item["predictions_sha256"] = digest(folder / "predictions.csv.gz")
                save_json(folder / "metrics.json", item)
                all_metrics.append(item)
                log("fit_completed", seed=seed, fold=fold, seconds=item["fit_predict_seconds"], balanced_accuracy=item["balanced_accuracy"], roc_auc=item["roc_auc"])
        metric_names = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
        per_seed = {}
        for seed in SEEDS:
            items = [m for m in all_metrics if m["seed"] == seed]
            per_seed[str(seed)] = {
                "mean": {k: float(np.mean([m[k] for m in items])) for k in metric_names},
                "fold_std_ddof0": {k: float(np.std([m[k] for m in items], ddof=0)) for k in metric_names},
            }
        summary = {
            "task": TASK, "rows": len(y), "features": 132, "per_seed": per_seed,
            "mean_across_seed_means": {k: float(np.mean([v["mean"][k] for v in per_seed.values()])) for k in metric_names},
            "std_across_seed_means_ddof0": {k: float(np.std([v["mean"][k] for v in per_seed.values()], ddof=0)) for k in metric_names},
            "historical_folds": reference_metrics,
            "historical_mean": {k: float(np.mean([v[k] for v in reference_metrics.values()])) for k in ["balanced_accuracy", "accuracy", "f1"]},
            "folds": all_metrics,
        }
        save_json(output / "summary.json", summary)
        log("run_completed", mean_balanced_accuracy=summary["mean_across_seed_means"]["balanced_accuracy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve())
