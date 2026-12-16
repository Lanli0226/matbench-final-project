"""Recompute held-out metrics for all four tasks directly against official labels."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import ijson
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from prepare_mp import SOURCE
from train_screening import GAP_HASH, SPLITS_HASH, SPLITS_PATH


def verify(data, runs):
    hashes = {name: spec[1] for name, spec in SOURCE.items()}
    hashes.update(matbench_expt_gap=GAP_HASH, matbench_expt_is_metal="8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887")
    assert hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest() == SPLITS_HASH
    splits = json.loads(SPLITS_PATH.read_bytes())["splits"]
    report, predictions, labels, inputs = {}, {}, {}, {}
    for task, digest in hashes.items():
        path = data / (task + ".json.gz")
        with path.open("rb") as raw:
            assert hashlib.file_digest(raw, "sha256").hexdigest() == digest
        truth, formulas = [], []
        with gzip.open(path) as raw:
            for material, target in ijson.items(raw, "data.item", use_float=True):
                truth.append(target)
                if isinstance(material, str):
                    formulas.append(material)
        n = len(truth)
        prefix = task.replace("matbench", "mb").replace("_", "-")
        ids = [f"{prefix}-{i:0{len(str(n))}d}" for i in range(1, n + 1)]
        key = dict(zip(ids, range(n)))
        pred = np.full(n, np.nan)
        experimental_gap = task == "matbench_expt_gap"
        classifier = task.endswith("metal")
        root = runs / ("official-v1" if experimental_gap else task)
        summary = json.loads((root / "summary.json").read_text())
        scores = []
        for fold, split in sorted(splits[task].items()):
            assert set(split["train"]).isdisjoint(split["test"])
            filename = root / fold / ("predictions.csv" if experimental_gap else "predictions.csv.gz")
            with (open if experimental_gap else gzip.open)(filename, "rt") as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == len(split["test"]) and {r["id"] for r in rows} == set(split["test"])
            idx = [key[r["id"]] for r in rows]
            y = np.array([truth[i] for i in idx])
            p = np.array([float(r["predicted_gap_A_eV" if experimental_gap else "prediction"]) for r in rows])
            assert np.array_equal(y, [float(r["gap_eV" if experimental_gap else "target"]) for r in rows])
            assert np.isnan(pred[idx]).all() and np.isfinite(p).all()
            pred[idx] = p
            if classifier:
                assert np.all((p >= 0) & (p <= 1))
                decision = p > 0.5
                metrics = dict(rocauc=roc_auc_score(y,p), balanced_accuracy=balanced_accuracy_score(y,decision),
                               accuracy=accuracy_score(y,decision), f1=f1_score(y,decision))
            else:
                metrics = dict(mae=np.mean(abs(y-p)), rmse=np.sqrt(np.mean((y-p)**2)))
            scores.append(metrics)
        assert np.isfinite(pred).all()
        means = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
        expected = {"mae": summary["totals"]["mean_fold_mae_A_eV"]} if experimental_gap else summary["means"]
        assert all(abs(means[k] - v) < 1e-10 for k,v in expected.items())
        report[task] = dict(samples=n, means=means)
        predictions[task], labels[task], inputs[task] = pred, np.array(truth), formulas
    for domain in ("expt","mp"):
        gap = "matbench_" + domain + "_gap"
        cls = "matbench_" + domain + "_is_metal"
        if domain == "mp":
            # Exact rowwise structure equality was checked by prepare_mp before training.
            manifest = json.loads((Path(__file__).parent / "reports/mp-preparation.json").read_text())
            assert manifest["structure_pairs_exactly_equal"] == len(labels[gap])
            gaps = labels[gap]
        else:
            by_formula = dict(zip(inputs[gap], labels[gap]))
            gaps = np.array([by_formula.get(f, np.nan) for f in inputs[cls]])
        known = np.isfinite(gaps)
        assert np.array_equal(labels[cls][known], gaps[known] == 0)
        groups = {}
        for name, mask in [("(0,0.5]", (gaps>0)&(gaps<=0.5)), ("(0.5,3]", (gaps>0.5)&(gaps<=3)), (">3", gaps>3)]:
            groups[name] = dict(false_metals=int((predictions[cls][mask]>0.5).sum()), samples=int(mask.sum()))
        report[cls]["false_metals_by_gap_eV"] = groups
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.runs), indent=2, allow_nan=False))
