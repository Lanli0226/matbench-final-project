"""Verify saved RF predictions independently against raw labels and official folds."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = next(path for path in HERE.parents if (path / ".git").exists())
TASK = "matbench_expt_is_metal"


def verify(data, output):
    metadata = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    split_file = REPO / "matbench/matbench_v0.1_validation.json"
    reference_file = REPO / "benchmarks/matbench_v0.1_rf/results.json.gz"
    snapshots = output / "provenance"
    for path, expected in [(data, metadata["data_sha256"]), (split_file, metadata["split_sha256"]), (reference_file, metadata["reference_sha256"]), (snapshots / "run.py", metadata["runner_sha256"]), (snapshots / "protocol.md", metadata["protocol_sha256"]), (snapshots / "uv.lock", metadata["lock_sha256"])]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    with gzip.open(data, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    truth = {f"mb-expt-is-metal-{i:04d}": (f, y) for i, (f, y) in enumerate(raw["data"], 1)}
    assert len(truth) == 4921 and sum(y for _, y in truth.values()) == 2451
    folds = json.loads(split_file.read_text(encoding="utf-8"))["splits"][TASK]
    with gzip.open(reference_file, "rt", encoding="utf-8") as stream:
        reference = json.load(stream)["tasks"][TASK]["results"]
    with np.load(output / "features.npz", allow_pickle=False) as archive:
        assert archive["x"].shape == (4921, 132) and np.isfinite(archive["x"]).all()
        assert archive["ids"].tolist() == list(truth)
        assert np.array_equal(archive["y"], [y for _, y in truth.values()])
    results = {}
    for seed in metadata["seeds"]:
        seen = set()
        scores = []
        for fold, partition in sorted(folds.items()):
            path = output / f"seed_{seed}" / fold / "predictions.csv.gz"
            rows = pd.read_csv(path)
            assert rows.id.is_unique and set(rows.id) == set(partition["test"])
            assert set(partition["train"]).isdisjoint(rows.id) and seen.isdisjoint(rows.id)
            seen.update(rows.id)
            assert rows.formula.tolist() == [truth[k][0] for k in rows.id]
            y = np.array([truth[k][1] for k in rows.id], dtype=int)
            np.testing.assert_array_equal(rows.target, y)
            p = rows.probability_metal.to_numpy()
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            hard = p > .5
            np.testing.assert_array_equal(rows.prediction.astype(int), hard)
            historical = np.array([reference[fold]["data"][k] for k in rows.id], dtype=int)
            np.testing.assert_array_equal(rows.historical_prediction, historical)
            values = {
                "balanced_accuracy": float(balanced_accuracy_score(y, hard)),
                "roc_auc": float(roc_auc_score(y, p)),
                "accuracy": float(accuracy_score(y, hard)),
                "f1": float(f1_score(y, hard)),
            }
            saved = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == saved["predictions_sha256"]
            for key, value in values.items():
                assert abs(value - saved[key]) < 1e-12, (seed, fold, key)
            assert saved["confusion_matrix"] == confusion_matrix(y, hard, labels=[0, 1]).tolist()
            assert abs(balanced_accuracy_score(y, historical) - summary["historical_folds"][fold]["balanced_accuracy"]) < 1e-12
            scores.append(values)
        assert seen == set(truth)
        results[str(seed)] = {
            "samples": len(seen),
            "means": {k: float(np.mean([row[k] for row in scores])) for k in scores[0]},
            "fold_std_ddof0": {k: float(np.std([row[k] for row in scores], ddof=0)) for k in scores[0]},
        }
        for key, value in results[str(seed)]["means"].items():
            assert abs(value - summary["per_seed"][str(seed)]["mean"][key]) < 1e-12
            assert abs(results[str(seed)]["fold_std_ddof0"][key] - summary["per_seed"][str(seed)]["fold_std_ddof0"][key]) < 1e-12
        print(f"PASS seed={seed}: all 4921 official IDs, labels, probabilities and five-fold metrics")
    for key in summary["mean_across_seed_means"]:
        values = [entry["means"][key] for entry in results.values()]
        assert abs(float(np.mean(values)) - summary["mean_across_seed_means"][key]) < 1e-12
        assert abs(float(np.std(values, ddof=0)) - summary["std_across_seed_means_ddof0"][key]) < 1e-12
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["event"] == "fit_started" for e in events) == 15
    assert sum(e["event"] == "fit_completed" for e in events) == 15
    assert events[-1]["event"] == "run_completed"
    return {"verified": True, "per_seed": results, "historical_probability_auc_available": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.data, args.output)
    path = args.output / "verification.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
