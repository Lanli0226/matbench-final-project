"""Execute five preregistered, independent RF improvements against one frozen baseline."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from run import REPO, SEEDS, TASK_ROOT, check_features, digest, estimator, load_data, metrics, save_json

BASELINE = TASK_ROOT / "runs/rf_magpie/official-fivefold"
THRESHOLDS = (.50, .45, .55, .40, .60)
STAGES = {1: "threshold", 2: "leaf_size", 3: "max_features", 4: "correlation_pruning", 5: "extra_trees"}


def model_for(stage, seed):
    model = estimator(seed).set_params(max_features=11)
    if stage == 2:
        model.set_params(min_samples_leaf=5)
    elif stage == 3:
        model.set_params(max_features=32)
    elif stage == 5:
        model = ExtraTreesClassifier(**model.get_params())
    elif stage not in (1, 4):
        raise ValueError("Unknown stage")
    return model


def choose_threshold(y, p):
    scores = [float(balanced_accuracy_score(y, np.asarray(p) > t)) for t in THRESHOLDS]
    best = max(scores)
    selected = next(t for t, score in zip(THRESHOLDS, scores) if best-score <= 1e-12)
    return selected, scores


def correlation_subset(x):
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Feature selection requires finite training rows")
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.abs(np.corrcoef(x, rowvar=False))
    correlation = np.nan_to_num(correlation, nan=0.0)
    retained = []
    for column in range(x.shape[1]):
        if not any(correlation[column, kept] >= .95 for kept in retained):
            retained.append(column)
    return np.array(retained, dtype=int)


def at_threshold(y, p, threshold):
    result = metrics(y, p)
    decision = np.asarray(p) > threshold
    result.update(balanced_accuracy=float(balanced_accuracy_score(y, decision)), accuracy=float(accuracy_score(y, decision)), f1=float(f1_score(y, decision)), confusion_matrix=confusion_matrix(y, decision, labels=[0, 1]).tolist())
    return result


def summarize(records):
    keys = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
    per_seed = {str(seed): {arm: {key: float(np.mean([row[arm][key] for row in records if row["seed"] == seed])) for key in keys} for arm in ["A", "B"]} for seed in SEEDS}
    paired = {f"fold_{fold}": {key: float(np.mean([row["delta_B_minus_A"][key] for row in records if row["fold"] == f"fold_{fold}"])) for key in keys} for fold in range(5)}
    ba = np.array([v["balanced_accuracy"] for v in paired.values()])
    return {"per_seed_means": per_seed, "fold_mean_paired_differences": paired, "mean": {arm: {key: float(np.mean([v[arm][key] for v in per_seed.values()])) for key in keys} for arm in ["A", "B"]}, "seed_mean_std_ddof0": {arm: {key: float(np.std([v[arm][key] for v in per_seed.values()], ddof=0)) for key in keys} for arm in ["A", "B"]}, "paired_ba_mean": float(ba.mean()), "paired_ba_fold_sd_ddof1": float(ba.std(ddof=1)), "descriptive_tie": bool(abs(ba.mean()) <= ba.std(ddof=1)), "folds": records}


def run(data, output):
    output.mkdir(parents=True, exist_ok=False)
    split_path = REPO / "matbench/matbench_v0.1_validation.json"
    ids, _, y, folds = load_data(data, split_path)
    previous = json.loads((BASELINE / "environment.json").read_text(encoding="utf-8"))
    for package, expected in previous["packages"].items():
        if version(package) != expected:
            raise ValueError(f"Original package changed: {package}")
    with np.load(BASELINE / "features.npz", allow_pickle=False) as archive:
        x, names = archive["x"], archive["feature_names"].tolist()
        if not np.array_equal(ids, archive["ids"]) or not np.array_equal(y, archive["y"]):
            raise ValueError("Original feature alignment changed")
    check_features(x, len(y))
    originals = {"features.npz": digest(BASELINE / "features.npz"), "environment.json": digest(BASELINE / "environment.json")}
    for seed in SEEDS:
        for fold in folds:
            relative = f"seed_{seed}/{fold}/predictions.csv.gz"
            originals[relative] = digest(BASELINE / relative)
    provenance = output / "provenance"
    provenance.mkdir()
    sources = {"optimize_five.py": Path(__file__), "run.py": Path(__file__).with_name("run.py"), "protocol.md": TASK_ROOT / "reports/rf_optimization_plan.md", "uv.lock": TASK_ROOT / "uv.lock"}
    for name, path in sources.items():
        shutil.copy2(path, provenance / name)
    parameters = {str(stage): {"class": type(model_for(stage, SEEDS[0])).__name__, "parameters": model_for(stage, SEEDS[0]).get_params()} for stage in STAGES}
    manifest = {"task": "matbench_expt_is_metal", "samples": len(y), "original_features": 132, "seeds": SEEDS, "stages": STAGES, "threshold_candidates_in_tie_priority": THRESHOLDS, "inner_splits": 3, "correlation_cutoff": .95, "parameters": parameters, "data_sha256": digest(data), "split_sha256": digest(split_path), "source_hashes": {name: digest(path) for name, path in sources.items()}, "baseline_artifact_hashes": originals, "packages": previous["packages"], "baseline_reused": True, "planned_new_fits": 105, "external_material_data": False, "stage_selection_policy": "All five independent interventions fixed before training; no outer-test winner propagation"}
    save_json(output / "manifest.json", manifest)
    with (output / "events.jsonl").open("x", encoding="utf-8") as events:
        def log(event, **fields):
            line = json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}, allow_nan=False)
            print(line, file=events, flush=True)
            print(line, flush=True)

        log("run_started", stages=5, samples=len(y), features=132, new_fits=105)
        for stage, name in STAGES.items():
            records = []
            log("stage_started", stage=stage, name=name)
            stage_root = output / f"stage_{stage:02d}_{name}"
            for seed in SEEDS:
                for fold, (train, test) in folds.items():
                    folder = stage_root / f"seed_{seed}" / fold
                    folder.mkdir(parents=True)
                    original = pd.read_csv(BASELINE / f"seed_{seed}" / fold / "predictions.csv.gz").set_index("id").loc[ids[test]]
                    p_a = original.probability_metal.to_numpy()
                    if not np.array_equal(original.target, y[test]):
                        raise ValueError("Frozen baseline targets differ")
                    threshold = .5
                    retained = np.arange(132)
                    selection = {}
                    start = perf_counter()
                    if stage == 1:
                        x_train, y_train = x[train], y[train]
                        oof = np.full(len(train), np.nan)
                        assignment = np.full(len(train), -1, dtype=int)
                        partitions = {}
                        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                        for inner, (fit, validation) in enumerate(splitter.split(x_train, y_train)):
                            log("fit_started", stage=stage, seed=seed, fold=fold, inner_fold=inner, train=len(fit), validation=len(validation))
                            model = model_for(stage, seed)
                            model.fit(x_train[fit], y_train[fit])
                            oof[validation] = model.predict_proba(x_train[validation])[:, 1]
                            assignment[validation] = inner
                            partitions[f"train_{inner}"] = ids[train[fit]]
                            partitions[f"validation_{inner}"] = ids[train[validation]]
                            log("fit_completed", stage=stage, seed=seed, fold=fold, inner_fold=inner)
                        if not np.isfinite(oof).all() or np.any(assignment < 0):
                            raise ValueError("Incomplete training-only OOF probabilities")
                        threshold, scores = choose_threshold(y_train, oof)
                        pd.DataFrame({"id": ids[train], "target": y_train, "probability": oof, "inner_fold": assignment}).to_csv(folder / "inner_oof.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                        np.savez_compressed(folder / "inner_partitions.npz", **partitions)
                        selection = {"selected_threshold": threshold, "candidate_inner_ba": scores, "inner_oof_sha256": digest(folder / "inner_oof.csv.gz"), "inner_partitions_sha256": digest(folder / "inner_partitions.npz")}
                        p_b = p_a.copy()
                    else:
                        if stage == 4:
                            retained = correlation_subset(x[train])
                            if len(retained) < 11:
                                raise ValueError("Pruning leaves fewer columns than the fixed RF candidate count")
                            selection = {"retained_indices": retained.tolist(), "retained_names": [names[i] for i in retained], "selector": "Pearson abs>=0.95; train-only; original order"}
                        log("fit_started", stage=stage, seed=seed, fold=fold, train=len(train), features=len(retained))
                        model = model_for(stage, seed)
                        model.fit(x[train][:, retained], y[train])
                        p_b = model.predict_proba(x[test][:, retained])[:, 1]
                        log("fit_completed", stage=stage, seed=seed, fold=fold)
                    item = {"stage": stage, "name": name, "seed": seed, "fold": fold, "n_train": len(train), "n_test": len(test), "features_B": len(retained), "threshold_A": .5, "threshold_B": threshold, "seconds": perf_counter()-start, "selection": selection, "A": at_threshold(y[test], p_a, .5), "B": at_threshold(y[test], p_b, threshold)}
                    item["delta_B_minus_A"] = {key: item["B"][key]-item["A"][key] for key in ["balanced_accuracy", "roc_auc", "accuracy", "f1"]}
                    frame = pd.DataFrame({"id": ids[test], "target": y[test], "probability_A": p_a, "probability_B": p_b, "prediction_A": p_a > .5, "prediction_B": p_b > threshold})
                    frame.to_csv(folder / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                    item["predictions_sha256"] = digest(folder / "predictions.csv.gz")
                    save_json(folder / "metrics.json", item)
                    records.append(item)
                    log("fold_completed", stage=stage, seed=seed, fold=fold, threshold_B=threshold, features_B=len(retained), ba_A=item["A"]["balanced_accuracy"], ba_B=item["B"]["balanced_accuracy"])
            summary = summarize(records)
            summary.update(stage=stage, name=name)
            save_json(stage_root / "summary.json", summary)
            log("stage_completed", stage=stage, ba_A=summary["mean"]["A"]["balanced_accuracy"], ba_B=summary["mean"]["B"]["balanced_accuracy"], descriptive_tie=summary["descriptive_tie"])
        log("run_completed", stages=5, new_fits=105)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve())
