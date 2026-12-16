"""Test one feature-block switch: original Magpie RF versus RF plus e-means distances."""

import argparse
import inspect
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import faiss
from faiss.contrib.e_means import NumpyEmeans
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run import REPO, SEEDS, TASK_ROOT, check_features, digest, estimator, load_data, metrics, save_json

BASELINE = TASK_ROOT / "runs/rf_magpie/official-fivefold"
K = 16
EPOCHS = 5


def classifier(seed):
    # Keep the original effective sqrt(132) candidate count when adding 16 columns.
    return estimator(seed).set_params(max_features=11)


def fit_representation(x_train, seed):
    if x_train.ndim != 2 or x_train.shape[1] != 132 or not np.isfinite(x_train).all():
        raise ValueError("Expected the original finite training matrix")
    scaler = StandardScaler().fit(x_train)
    z = np.ascontiguousarray(scaler.transform(x_train), dtype=np.float32)
    clusterer = NumpyEmeans(d=132, k=K, nepochs=EPOCHS, seed=seed)
    centers, _ = clusterer.train(z)
    centers = np.asarray(centers, dtype=np.float32)
    if centers.shape != (K, 132) or not np.isfinite(centers).all():
        raise ValueError("e-means returned invalid centers")
    return scaler, centers


def distances(x, scaler, centers):
    z = np.ascontiguousarray(scaler.transform(x), dtype=np.float32)
    result = euclidean_distances(z, centers, squared=True)
    if result.shape != (len(x), K) or not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("Invalid full-centroid distance block")
    return result


def run(data, output):
    output.mkdir(parents=True, exist_ok=False)
    ids, _, y, folds = load_data(data, REPO / "matbench/matbench_v0.1_validation.json")
    prior_environment = json.loads((BASELINE / "environment.json").read_text(encoding="utf-8"))
    for package, expected in prior_environment["packages"].items():
        if version(package) != expected:
            raise ValueError(f"Original package changed: {package}")
    for line in (BASELINE / "environment_freeze.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            package, expected = line.split("==", 1)
            if version(package) != expected:
                raise ValueError(f"Original transitive package changed: {package}")
    with np.load(BASELINE / "features.npz", allow_pickle=False) as bundle:
        x = bundle["x"]
        if not np.array_equal(ids, bundle["ids"]) or not np.array_equal(y, bundle["y"]):
            raise ValueError("Original matrix is not aligned to the official dataset")
    check_features(x, len(y))
    model_parameters = classifier(SEEDS[0]).get_params()
    if {k for k, v in prior_environment["parameters"].items() if v != model_parameters[k]} != {"max_features"}:
        raise ValueError("Unexpected baseline parameter change")
    if prior_environment["parameters"]["max_features"] != "sqrt" or model_parameters["max_features"] != int(np.sqrt(x.shape[1])):
        raise ValueError("Effective per-node candidate count is not preserved")
    originals = {"features.npz": digest(BASELINE / "features.npz"), "environment.json": digest(BASELINE / "environment.json")}
    for seed in SEEDS:
        for fold in folds:
            name = f"seed_{seed}/{fold}/predictions.csv.gz"
            originals[name] = digest(BASELINE / name)
    provenance = output / "provenance"
    provenance.mkdir()
    snapshots = {"ablate_e_means.py": Path(__file__), "run.py": Path(__file__).with_name("run.py"), "protocol.md": TASK_ROOT / "reports/e_means_protocol.md", "uv.lock": TASK_ROOT / "uv.lock"}
    for name, path in snapshots.items():
        shutil.copy2(path, provenance / name)
    manifest = {"dataset": "matbench_expt_is_metal", "data_sha256": digest(data), "split_sha256": digest(REPO / "matbench/matbench_v0.1_validation.json"), "original_features": 132, "added_derived_features": K, "clusters": K, "nepochs": EPOCHS, "seeds": SEEDS, "model_parameters": model_parameters, "original_packages": prior_environment["packages"], "faiss_cpu": version("faiss-cpu"), "faiss_release_commit": "6ccfd5f9be2283ebc037564bb45c6ba63b71e96a", "faiss_numpy_source_sha256": digest(Path(inspect.getfile(NumpyEmeans))), "baseline_artifact_hashes": originals, "source_hashes": {name: digest(path) for name, path in snapshots.items()}, "external_material_data": False, "switch": "append 16 train-only e-means squared distances", "scaler_fit_policy": "outer-training rows only", "cluster_fit_policy": "outer-training rows only; no labels"}
    save_json(output / "manifest.json", manifest)
    faiss.omp_set_num_threads(2)
    records = []
    with (output / "events.jsonl").open("x", encoding="utf-8") as events:
        def log(event, **fields):
            encoded = json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}, allow_nan=False)
            print(encoded, file=events, flush=True)
            print(encoded, flush=True)

        log("run_started", clusters=K, epochs=EPOCHS, original_features=132, appended_features=K, faiss=faiss.__version__)
        with threadpool_limits(limits=2):
            for seed in SEEDS:
                for fold, (train, test) in folds.items():
                    folder = output / f"seed_{seed}" / fold
                    folder.mkdir(parents=True)
                    start = perf_counter()
                    scaler, centers = fit_representation(x[train], seed)
                    block_train = distances(x[train], scaler, centers)
                    block_test = distances(x[test], scaler, centers)
                    x_b_train = np.column_stack([x[train], block_train])
                    x_b_test = np.column_stack([x[test], block_test])
                    assert np.array_equal(x_b_train[:, :132], x[train])
                    assert np.array_equal(x_b_test[:, :132], x[test])
                    np.savez_compressed(folder / "representation.npz", center=centers, mean=scaler.mean_, scale=scaler.scale_, variance=scaler.var_, train_ids=ids[train])
                    item = {"seed": seed, "fold": fold, "n_train": len(train), "n_test": len(test), "representation_seconds": perf_counter()-start, "representation_sha256": digest(folder / "representation.npz")}
                    log("representation_ready", seed=seed, fold=fold, seconds=item["representation_seconds"], train_rows=len(train))
                    old = pd.read_csv(BASELINE / f"seed_{seed}" / fold / "predictions.csv.gz").set_index("id").loc[ids[test]]
                    predictions = pd.DataFrame({"id": ids[test], "target": y[test]})
                    for arm, train_x, test_x in [("A", x[train], x[test]), ("B", x_b_train, x_b_test)]:
                        log("fit_started", seed=seed, fold=fold, arm=arm, features=train_x.shape[1])
                        model = classifier(seed)
                        start = perf_counter()
                        model.fit(train_x, y[train])
                        if model.estimators_[0].max_features_ != 11:
                            raise ValueError("Effective RF candidate count changed")
                        p = model.predict_proba(test_x)[:, 1]
                        if arm == "A":
                            if not np.allclose(p, old.probability_metal, atol=1e-12, rtol=0) or not np.array_equal(p > .5, old.prediction.astype(bool)):
                                raise ValueError("Baseline replay no longer matches; stop comparison")
                        predictions[f"probability_{arm}"] = p
                        item[arm] = {**metrics(y[test], p), "features": train_x.shape[1], "fit_predict_seconds": perf_counter()-start, "effective_max_features": 11}
                        log("fit_completed", seed=seed, fold=fold, arm=arm, balanced_accuracy=item[arm]["balanced_accuracy"], roc_auc=item[arm]["roc_auc"])
                    item["delta_B_minus_A"] = {k: item["B"][k]-item["A"][k] for k in ["balanced_accuracy", "roc_auc", "accuracy", "f1"]}
                    predictions.to_csv(folder / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                    item["predictions_sha256"] = digest(folder / "predictions.csv.gz")
                    save_json(folder / "metrics.json", item)
                    records.append(item)
        keys = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
        per_seed = {str(seed): {arm: {k: float(np.mean([r[arm][k] for r in records if r["seed"] == seed])) for k in keys} for arm in ["A", "B"]} for seed in SEEDS}
        paired = {fold: {k: float(np.mean([r["delta_B_minus_A"][k] for r in records if r["fold"] == fold])) for k in keys} for fold in folds}
        ba_deltas = [v["balanced_accuracy"] for v in paired.values()]
        summary = {"per_seed_means": per_seed, "fold_mean_paired_differences": paired, "mean": {arm: {k: float(np.mean([v[arm][k] for v in per_seed.values()])) for k in keys} for arm in ["A", "B"]}, "seed_mean_std_ddof0": {arm: {k: float(np.std([v[arm][k] for v in per_seed.values()], ddof=0)) for k in keys} for arm in ["A", "B"]}, "paired_ba_mean": float(np.mean(ba_deltas)), "paired_ba_fold_sd_ddof1": float(np.std(ba_deltas, ddof=1)), "descriptive_tie": bool(abs(np.mean(ba_deltas)) <= np.std(ba_deltas, ddof=1)), "folds": records}
        save_json(output / "summary.json", summary)
        log("run_completed", paired_ba_mean=summary["paired_ba_mean"], descriptive_tie=summary["descriptive_tie"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve())
