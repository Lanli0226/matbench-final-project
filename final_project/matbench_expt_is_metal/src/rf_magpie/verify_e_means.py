"""Independently check the train-only e-means feature-block experiment."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

TASK_ROOT = Path(__file__).resolve().parents[2]
REPO = next(p for p in TASK_ROOT.parents if (p / ".git").exists())
BASELINE = TASK_ROOT / "runs/rf_magpie/official-fivefold"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data, output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert sha(data) == manifest["data_sha256"]
    split_path = REPO / "matbench/matbench_v0.1_validation.json"
    assert sha(split_path) == manifest["split_sha256"]
    for name, digest in manifest["source_hashes"].items():
        assert sha(output / "provenance" / name) == digest
    for name, digest in manifest["baseline_artifact_hashes"].items():
        assert sha(BASELINE / name) == digest
    assert manifest["original_features"] == 132 and manifest["added_derived_features"] == 16
    assert manifest["clusters"] == 16 and manifest["nepochs"] == 5
    assert manifest["model_parameters"]["max_features"] == 11
    assert manifest["model_parameters"]["n_estimators"] == 500
    assert manifest["external_material_data"] is False
    with gzip.open(data, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)["data"]
    truth = {f"mb-expt-is-metal-{i:04d}": int(y) for i, (_, y) in enumerate(raw, 1)}
    ids = np.array(list(truth))
    by_id = {key: i for i, key in enumerate(ids)}
    folds = json.loads(split_path.read_text(encoding="utf-8"))["splits"]["matbench_expt_is_metal"]
    with np.load(BASELINE / "features.npz", allow_pickle=False) as bundle:
        x = bundle["x"]
        assert x.shape == (4921, 132) and np.isfinite(x).all()
        np.testing.assert_array_equal(bundle["ids"], ids)
    keys = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
    records = []
    for seed in manifest["seeds"]:
        seen = set()
        for fold, partition in sorted(folds.items()):
            folder = output / f"seed_{seed}" / fold
            path = folder / "predictions.csv.gz"
            df = pd.read_csv(path)
            item = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            assert sha(path) == item["predictions_sha256"]
            assert sha(folder / "representation.npz") == item["representation_sha256"]
            assert df.id.is_unique and set(df.id) == set(partition["test"])
            assert seen.isdisjoint(df.id) and set(partition["train"]).isdisjoint(df.id)
            seen.update(df.id)
            y = np.array([truth[k] for k in df.id])
            np.testing.assert_array_equal(df.target, y)
            train = np.array([by_id[k] for k in partition["train"]])
            with np.load(folder / "representation.npz", allow_pickle=False) as fitted:
                np.testing.assert_array_equal(fitted["train_ids"], ids[train])
                np.testing.assert_allclose(fitted["mean"], x[train].mean(axis=0), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(fitted["variance"], x[train].var(axis=0), rtol=1e-10, atol=1e-10)
                assert fitted["center"].shape == (16, 132) and np.isfinite(fitted["center"]).all()
                assert fitted["scale"].shape == (132,) and np.all(fitted["scale"] > 0)
            old = pd.read_csv(BASELINE / f"seed_{seed}" / fold / "predictions.csv.gz").set_index("id").loc[df.id]
            np.testing.assert_allclose(df.probability_A, old.probability_metal, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(df.probability_A.gt(.5), old.prediction.astype(bool))
            for arm, dimension in [("A", 132), ("B", 148)]:
                p = df[f"probability_{arm}"].to_numpy()
                assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
                calculated = {"balanced_accuracy": balanced_accuracy_score(y, p > .5), "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p > .5), "f1": f1_score(y, p > .5)}
                for k, value in calculated.items():
                    assert abs(value - item[arm][k]) < 1e-12
                assert item[arm]["features"] == dimension and item[arm]["effective_max_features"] == 11
                assert item[arm]["confusion_matrix"] == confusion_matrix(y, p > .5, labels=[0, 1]).tolist()
            for key in keys:
                assert abs(item["delta_B_minus_A"][key] - item["B"][key] + item["A"][key]) < 1e-12
            records.append(item)
        assert seen == set(truth)
        for arm in ["A", "B"]:
            for key in keys:
                value = np.mean([r[arm][key] for r in records if r["seed"] == seed])
                assert abs(value - summary["per_seed_means"][str(seed)][arm][key]) < 1e-12
        print(f"PASS seed={seed}: official labels, baseline replay, train-only scaler and paired metrics")
    for arm in ["A", "B"]:
        for key in keys:
            values = [v[arm][key] for v in summary["per_seed_means"].values()]
            assert abs(np.mean(values) - summary["mean"][arm][key]) < 1e-12
            assert abs(np.std(values, ddof=0) - summary["seed_mean_std_ddof0"][arm][key]) < 1e-12
    paired_ba = []
    for fold in folds:
        for key in keys:
            value = np.mean([r["delta_B_minus_A"][key] for r in records if r["fold"] == fold])
            assert abs(value - summary["fold_mean_paired_differences"][fold][key]) < 1e-12
        paired_ba.append(summary["fold_mean_paired_differences"][fold]["balanced_accuracy"])
    assert abs(np.mean(paired_ba) - summary["paired_ba_mean"]) < 1e-12
    assert abs(np.std(paired_ba, ddof=1) - summary["paired_ba_fold_sd_ddof1"]) < 1e-12
    assert bool(abs(np.mean(paired_ba)) <= np.std(paired_ba, ddof=1)) == summary["descriptive_tie"]
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["event"] == "fit_completed" for e in events) == 30
    assert sum(e["event"] == "representation_ready" for e in events) == 15
    assert events[-1]["event"] == "run_completed"
    result = {"verified": True, "paired_folds": len(records), "official_samples_per_seed": len(truth), "rf_fits": 30, "cluster_fits": 15, "scaler_means_and_variances_match_train_only": True, "baseline_replay_matches": True, "baseline_files_unchanged": True, "effective_rf_max_features_both_arms": 11, "original_feature_columns": 132, "new_derived_columns": 16, "external_material_data": False, "mean_A": summary["mean"]["A"], "mean_B": summary["mean"]["B"], "descriptive_tie": summary["descriptive_tie"]}
    destination = output / "verification.json"
    if destination.exists():
        assert json.loads(destination.read_text(encoding="utf-8")) == result
    else:
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.data.resolve(), args.output.resolve())
