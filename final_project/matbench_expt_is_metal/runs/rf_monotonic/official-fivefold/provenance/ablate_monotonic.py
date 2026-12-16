"""Change only one RF parameter: monotonicity of the existing electronegativity range."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from run import REPO, SEEDS, TASK_ROOT, check_features, digest, estimator, load_data, metrics, save_json

FEATURE = "MagpieData range Electronegativity"
BASELINE = TASK_ROOT / "runs/rf_magpie/official-fivefold"
PROTOCOL = TASK_ROOT / "reports/rf_monotonic_protocol.md"


def make_model(seed, names, constrained):
    if len(names) != 132 or names.count(FEATURE) != 1:
        raise ValueError("The original 132 columns must contain the selected existing feature once")
    model = estimator(seed)
    if constrained:
        constraints = [0] * len(names)
        constraints[names.index(FEATURE)] = -1
        model.set_params(monotonic_cst=constraints)
    return model


def monotonic_diagnostic(model, x_train, column):
    anchors = x_train[:16].copy()
    grid = np.linspace(x_train[:, column].min(), x_train[:, column].max(), 17)
    probe = np.repeat(anchors, len(grid), axis=0)
    probe[:, column] = np.tile(grid, len(anchors))
    p = model.predict_proba(probe)[:, 1].reshape(len(anchors), len(grid))
    differences = np.diff(p, axis=1)
    return {"anchors": len(anchors), "grid_points": len(grid), "max_increase": float(differences.max()), "violations": int((differences > 1e-12).sum())}


def run(data, output):
    output.mkdir(parents=True, exist_ok=False)
    ids, formulas, y, folds = load_data(data, REPO / "matbench/matbench_v0.1_validation.json")
    original_environment = json.loads((BASELINE / "environment.json").read_text(encoding="utf-8"))
    for package, expected in original_environment["packages"].items():
        if version(package) != expected:
            raise ValueError(f"Environment changed: {package}")
    with np.load(BASELINE / "features.npz", allow_pickle=False) as bundle:
        x, names = bundle["x"], bundle["feature_names"].tolist()
        if not np.array_equal(bundle["ids"], ids) or not np.array_equal(bundle["y"], y):
            raise ValueError("Original feature IDs/targets differ from official data")
    check_features(x, len(y))
    column = names.index(FEATURE)
    params_a = make_model(SEEDS[0], names, False).get_params()
    params_b = make_model(SEEDS[0], names, True).get_params()
    if {k for k in params_a if params_a[k] != params_b[k]} != {"monotonic_cst"}:
        raise ValueError("More than one model parameter differs")
    if params_a != original_environment["parameters"]:
        raise ValueError("Baseline parameters differ from the preceding run")
    source_files = {"ablate_monotonic.py": Path(__file__), "run.py": Path(__file__).with_name("run.py"), "protocol.md": PROTOCOL, "uv.lock": TASK_ROOT / "uv.lock"}
    provenance = output / "provenance"
    provenance.mkdir()
    for name, path in source_files.items():
        shutil.copy2(path, provenance / name)
    artifact_hashes = {"features.npz": digest(BASELINE / "features.npz"), "environment.json": digest(BASELINE / "environment.json")}
    for seed in SEEDS:
        for fold in folds:
            relative = f"seed_{seed}/{fold}/predictions.csv.gz"
            artifact_hashes[relative] = digest(BASELINE / relative)
    manifest = {"task": "matbench_expt_is_metal", "samples": len(y), "features": len(names), "selected_feature": FEATURE, "selected_column": column, "seeds": SEEDS, "sole_changed_parameter": "monotonic_cst", "parameters_A": params_a, "parameters_B": params_b, "baseline_artifact_hashes": artifact_hashes, "source_hashes": {name: digest(path) for name, path in source_files.items()}, "data_sha256": digest(data), "split_sha256": digest(REPO / "matbench/matbench_v0.1_validation.json"), "packages": original_environment["packages"], "new_samples_or_features": False}
    save_json(output / "manifest.json", manifest)
    results = []
    with (output / "events.jsonl").open("x", encoding="utf-8") as stream:
        def log(event, **fields):
            encoded = json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}, allow_nan=False)
            print(encoded, file=stream, flush=True)
            print(encoded, flush=True)

        log("run_started", samples=len(y), features=len(names), sole_changed_parameter="monotonic_cst")
        for seed in SEEDS:
            for fold, (train, test) in folds.items():
                folder = output / f"seed_{seed}" / fold
                folder.mkdir(parents=True)
                old = pd.read_csv(BASELINE / f"seed_{seed}" / fold / "predictions.csv.gz").set_index("id").loc[ids[test]]
                frame = pd.DataFrame({"id": ids[test], "target": y[test]})
                item = {"seed": seed, "fold": fold, "n_train": len(train), "n_test": len(test)}
                for arm, constrained in [("A", False), ("B", True)]:
                    log("fit_started", seed=seed, fold=fold, arm=arm)
                    start = perf_counter()
                    model = make_model(seed, names, constrained)
                    model.fit(x[train], y[train])
                    p = model.predict_proba(x[test])[:, 1]
                    if arm == "A":
                        max_difference = float(np.max(np.abs(p - old.probability_metal.to_numpy())))
                        if max_difference > 1e-12 or not np.array_equal(p > .5, old.prediction.astype(int)):
                            raise ValueError("Baseline replay differs; stop single-variable comparison")
                        item["baseline_max_probability_difference"] = max_difference
                    diagnosis = monotonic_diagnostic(model, x[train], column)
                    if constrained and diagnosis["violations"]:
                        raise ValueError("The constrained model violates the diagnostic monotonicity grid")
                    item[arm] = {**metrics(y[test], p), "fit_predict_seconds": perf_counter() - start, "monotonic_diagnostic": diagnosis}
                    frame[f"probability_{arm}"] = p
                    log("fit_completed", seed=seed, fold=fold, arm=arm, balanced_accuracy=item[arm]["balanced_accuracy"], roc_auc=item[arm]["roc_auc"], monotonic_violations=diagnosis["violations"])
                item["delta_B_minus_A"] = {k: item["B"][k] - item["A"][k] for k in ["balanced_accuracy", "roc_auc", "accuracy", "f1"]}
                frame.to_csv(folder / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                item["predictions_sha256"] = digest(folder / "predictions.csv.gz")
                save_json(folder / "metrics.json", item)
                results.append(item)
        keys = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
        seed_means = {str(seed): {arm: {k: float(np.mean([r[arm][k] for r in results if r["seed"] == seed])) for k in keys} for arm in ["A", "B"]} for seed in SEEDS}
        by_fold = {fold: {k: float(np.mean([r["delta_B_minus_A"][k] for r in results if r["fold"] == fold])) for k in keys} for fold in folds}
        delta_ba = np.array([v["balanced_accuracy"] for v in by_fold.values()])
        summary = {"per_seed_means": seed_means, "fold_mean_paired_differences": by_fold, "mean": {arm: {k: float(np.mean([v[arm][k] for v in seed_means.values()])) for k in keys} for arm in ["A", "B"]}, "seed_mean_std_ddof0": {arm: {k: float(np.std([v[arm][k] for v in seed_means.values()], ddof=0)) for k in keys} for arm in ["A", "B"]}, "paired_ba_mean": float(delta_ba.mean()), "paired_ba_fold_sd_ddof1": float(delta_ba.std(ddof=1)), "descriptive_tie": bool(abs(delta_ba.mean()) <= delta_ba.std(ddof=1)), "folds": results}
        save_json(output / "summary.json", summary)
        log("run_completed", paired_ba_mean=summary["paired_ba_mean"], descriptive_tie=summary["descriptive_tie"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve())
