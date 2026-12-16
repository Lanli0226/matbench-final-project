"""Independently recompute the single-parameter RF ablation from saved predictions."""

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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data, output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert digest(data) == manifest["data_sha256"]
    split_path = REPO / "matbench/matbench_v0.1_validation.json"
    assert digest(split_path) == manifest["split_sha256"]
    for relative, expected in manifest["baseline_artifact_hashes"].items():
        assert digest(BASELINE / relative) == expected
    for relative, expected in manifest["source_hashes"].items():
        assert digest(output / "provenance" / relative) == expected
    a, b = manifest["parameters_A"], manifest["parameters_B"]
    assert {k for k in a if a[k] != b[k]} == {"monotonic_cst"}
    assert a == json.loads((BASELINE / "environment.json").read_text(encoding="utf-8"))["parameters"]
    with np.load(BASELINE / "features.npz", allow_pickle=False) as bundle:
        names = bundle["feature_names"].tolist()
        assert bundle["x"].shape == (4921, 132)
        assert np.isfinite(bundle["x"]).all()
    assert len(b["monotonic_cst"]) == 132
    selected = names.index("MagpieData range Electronegativity")
    assert [i for i, value in enumerate(b["monotonic_cst"]) if value] == [selected]
    assert b["monotonic_cst"][selected] == -1
    assert manifest["new_samples_or_features"] is False
    with gzip.open(data, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)["data"]
    truth = {f"mb-expt-is-metal-{i:04d}": int(y) for i, (_, y) in enumerate(raw, 1)}
    folds = json.loads(split_path.read_text(encoding="utf-8"))["splits"]["matbench_expt_is_metal"]
    metric_names = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
    records = []
    for seed in manifest["seeds"]:
        seen = set()
        for fold, split in sorted(folds.items()):
            folder = output / f"seed_{seed}" / fold
            path = folder / "predictions.csv.gz"
            df = pd.read_csv(path)
            item = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            assert digest(path) == item["predictions_sha256"]
            assert df.id.is_unique and set(df.id) == set(split["test"])
            assert seen.isdisjoint(df.id) and set(split["train"]).isdisjoint(df.id)
            seen.update(df.id)
            y = np.array([truth[k] for k in df.id])
            np.testing.assert_array_equal(df.target, y)
            old = pd.read_csv(BASELINE / f"seed_{seed}" / fold / "predictions.csv.gz").set_index("id").loc[df.id]
            np.testing.assert_allclose(df.probability_A, old.probability_metal, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(df.probability_A.gt(.5), old.prediction.astype(bool))
            for arm in ["A", "B"]:
                p = df[f"probability_{arm}"].to_numpy()
                assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
                computed = {"balanced_accuracy": balanced_accuracy_score(y, p > .5), "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p > .5), "f1": f1_score(y, p > .5)}
                for k, value in computed.items():
                    assert abs(value - item[arm][k]) < 1e-12
                assert item[arm]["confusion_matrix"] == confusion_matrix(y, p > .5, labels=[0, 1]).tolist()
            assert item["B"]["monotonic_diagnostic"]["violations"] == 0
            assert item["B"]["monotonic_diagnostic"]["max_increase"] <= 1e-12
            for key in metric_names:
                assert abs(item["B"][key] - item["A"][key] - item["delta_B_minus_A"][key]) < 1e-12
            records.append(item)
        assert seen == set(truth) and len(seen) == 4921
        for arm in ["A", "B"]:
            for key in metric_names:
                mean = np.mean([r[arm][key] for r in records if r["seed"] == seed])
                assert abs(mean - summary["per_seed_means"][str(seed)][arm][key]) < 1e-12
        print(f"PASS seed={seed}: paired A/B predictions, raw labels and baseline replay")
    for arm in ["A", "B"]:
        for key in metric_names:
            values = [summary["per_seed_means"][str(seed)][arm][key] for seed in manifest["seeds"]]
            assert abs(np.mean(values) - summary["mean"][arm][key]) < 1e-12
            assert abs(np.std(values, ddof=0) - summary["seed_mean_std_ddof0"][arm][key]) < 1e-12
    deltas = []
    for fold in folds:
        for key in metric_names:
            value = np.mean([r["delta_B_minus_A"][key] for r in records if r["fold"] == fold])
            assert abs(value - summary["fold_mean_paired_differences"][fold][key]) < 1e-12
        deltas.append(summary["fold_mean_paired_differences"][fold]["balanced_accuracy"])
    assert abs(np.mean(deltas) - summary["paired_ba_mean"]) < 1e-12
    assert abs(np.std(deltas, ddof=1) - summary["paired_ba_fold_sd_ddof1"]) < 1e-12
    assert bool(abs(np.mean(deltas)) <= np.std(deltas, ddof=1)) == summary["descriptive_tie"]
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["event"] == "fit_started" for e in events) == 30
    assert sum(e["event"] == "fit_completed" for e in events) == 30
    assert events[-1]["event"] == "run_completed"
    result = {"verified": True, "official_samples_per_seed": len(truth), "paired_folds": len(records), "fit_completions": 30, "only_monotonic_cst_changed": True, "original_baseline_files_unchanged": True, "baseline_replay_matches": True, "no_new_training_samples_or_feature_columns": True, "constrained_model_runtime_grid_violations": 0, "mean_A": summary["mean"]["A"], "mean_B": summary["mean"]["B"], "paired_ba_mean": float(np.mean(deltas)), "paired_ba_fold_sd_ddof1": float(np.std(deltas, ddof=1)), "descriptive_tie": summary["descriptive_tie"]}
    path = output / "verification.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.data.resolve(), args.output.resolve())
