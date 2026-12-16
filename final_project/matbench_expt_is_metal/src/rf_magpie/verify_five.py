"""Verify each optimization stage against raw labels and training-only selection evidence."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

TASK_ROOT = Path(__file__).resolve().parents[2]
REPO = next(p for p in TASK_ROOT.parents if (p / ".git").exists())
BASELINE = TASK_ROOT / "runs/rf_magpie/official-fivefold"
NAMES = {1:"threshold", 2:"leaf_size", 3:"max_features", 4:"correlation_pruning", 5:"extra_trees"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data, output, stages):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    split_path = REPO / "matbench/matbench_v0.1_validation.json"
    assert sha(data) == manifest["data_sha256"] and sha(split_path) == manifest["split_sha256"]
    for name, digest in manifest["source_hashes"].items():
        assert sha(output / "provenance" / name) == digest
    for name, digest in manifest["baseline_artifact_hashes"].items():
        assert sha(BASELINE / name) == digest
    assert manifest["samples"] == 4921 and manifest["original_features"] == 132
    assert manifest["external_material_data"] is False
    assert manifest["threshold_candidates_in_tie_priority"] == [.5,.45,.55,.4,.6]
    original = manifest["parameters"]["1"]["parameters"]
    for stage, key, value in [(2,"min_samples_leaf",5),(3,"max_features",32)]:
        candidate = manifest["parameters"][str(stage)]["parameters"]
        assert {k for k in original if original[k] != candidate[k]} == {key}
        assert candidate[key] == value
    assert manifest["parameters"]["4"]["parameters"] == original
    assert manifest["parameters"]["5"]["parameters"] == original
    assert manifest["parameters"]["5"]["class"] == "ExtraTreesClassifier"
    assert original["bootstrap"] is True and original["n_estimators"] == 500 and original["max_features"] == 11
    with gzip.open(data,"rt",encoding="utf-8") as stream:
        raw = json.load(stream)["data"]
    truth = {f"mb-expt-is-metal-{i:04d}":int(y) for i,(_,y) in enumerate(raw,1)}
    ids = np.array(list(truth)); by_id = {key:i for i,key in enumerate(ids)}
    folds = json.loads(split_path.read_text(encoding="utf-8"))["splits"]["matbench_expt_is_metal"]
    with np.load(BASELINE / "features.npz",allow_pickle=False) as archive:
        x, names = archive["x"], archive["feature_names"].tolist()
        np.testing.assert_array_equal(archive["ids"],ids)
    keys = ["balanced_accuracy","roc_auc","accuracy","f1"]
    results = {}
    for stage in stages:
        stage_root = output / f"stage_{stage:02d}_{NAMES[stage]}"
        summary = json.loads((stage_root / "summary.json").read_text(encoding="utf-8"))
        records = []
        for seed in manifest["seeds"]:
            seen = set()
            for fold, split in sorted(folds.items()):
                folder = stage_root / f"seed_{seed}" / fold
                path = folder / "predictions.csv.gz"
                df = pd.read_csv(path,float_precision="round_trip")
                item = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
                assert sha(path) == item["predictions_sha256"]
                assert df.id.is_unique and set(df.id) == set(split["test"])
                assert seen.isdisjoint(df.id) and set(split["train"]).isdisjoint(df.id)
                seen.update(df.id)
                y = np.array([truth[k] for k in df.id])
                np.testing.assert_array_equal(df.target,y)
                baseline = pd.read_csv(BASELINE / f"seed_{seed}" / fold / "predictions.csv.gz",float_precision="round_trip").set_index("id").loc[df.id]
                np.testing.assert_allclose(df.probability_A,baseline.probability_metal,atol=1e-12,rtol=0)
                assert item["threshold_A"] == .5
                train = np.array([by_id[k] for k in split["train"]])
                if stage == 1:
                    np.testing.assert_array_equal(df.probability_A,df.probability_B)
                    inner_path = folder / "inner_oof.csv.gz"
                    assert sha(inner_path) == item["selection"]["inner_oof_sha256"]
                    assert sha(folder / "inner_partitions.npz") == item["selection"]["inner_partitions_sha256"]
                    oof = pd.read_csv(inner_path,float_precision="round_trip").set_index("id").loc[ids[train]]
                    assert oof.index.is_unique and set(oof.index) == set(split["train"])
                    np.testing.assert_array_equal(oof.target,[truth[k] for k in oof.index])
                    assert np.isfinite(oof.probability).all() and oof.probability.between(0,1).all()
                    inner_cv = StratifiedKFold(n_splits=3,shuffle=True,random_state=seed)
                    with np.load(folder / "inner_partitions.npz",allow_pickle=False) as partitions:
                        for inner,(fit,validation) in enumerate(inner_cv.split(x[train],oof.target)):
                            np.testing.assert_array_equal(partitions[f"train_{inner}"],ids[train[fit]])
                            np.testing.assert_array_equal(partitions[f"validation_{inner}"],ids[train[validation]])
                            assert set(partitions[f"train_{inner}"]).isdisjoint(partitions[f"validation_{inner}"])
                            assert set(partitions[f"train_{inner}"]) | set(partitions[f"validation_{inner}"]) == set(split["train"])
                            np.testing.assert_array_equal(oof.inner_fold.to_numpy()[validation],np.full(len(validation),inner))
                    scores = [balanced_accuracy_score(oof.target,oof.probability.gt(t)) for t in manifest["threshold_candidates_in_tie_priority"]]
                    np.testing.assert_allclose(scores,item["selection"]["candidate_inner_ba"],atol=1e-12,rtol=0)
                    expected = next(t for t,score in zip(manifest["threshold_candidates_in_tie_priority"],scores) if max(scores)-score <= 1e-12)
                    assert expected == item["threshold_B"] == item["selection"]["selected_threshold"]
                else:
                    assert item["threshold_B"] == .5
                if stage == 4:
                    correlations = pd.DataFrame(x[train]).corr().abs().fillna(0).to_numpy()
                    retained = []
                    for i in range(132):
                        if all(correlations[i,j] < .95 for j in retained):
                            retained.append(i)
                    assert retained == item["selection"]["retained_indices"]
                    assert [names[i] for i in retained] == item["selection"]["retained_names"]
                    assert item["features_B"] == len(retained) >= 11
                else:
                    assert item["features_B"] == 132
                for arm in ["A","B"]:
                    p = df[f"probability_{arm}"].to_numpy()
                    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
                    threshold = item[f"threshold_{arm}"]
                    hard = p > threshold
                    np.testing.assert_array_equal(df[f"prediction_{arm}"].astype(int),hard)
                    computed = {"balanced_accuracy":balanced_accuracy_score(y,hard),"roc_auc":roc_auc_score(y,p),"accuracy":accuracy_score(y,hard),"f1":f1_score(y,hard)}
                    for k,value in computed.items():
                        assert abs(value-item[arm][k]) < 1e-12,(stage,seed,fold,k)
                    assert item[arm]["confusion_matrix"] == confusion_matrix(y,hard,labels=[0,1]).tolist()
                for key in keys:
                    assert abs(item["B"][key]-item["A"][key]-item["delta_B_minus_A"][key]) < 1e-12
                records.append(item)
            assert seen == set(truth)
            for arm in ["A","B"]:
                for key in keys:
                    value = np.mean([r[arm][key] for r in records if r["seed"]==seed])
                    assert abs(value-summary["per_seed_means"][str(seed)][arm][key]) < 1e-12
        for arm in ["A","B"]:
            for key in keys:
                values = [v[arm][key] for v in summary["per_seed_means"].values()]
                assert abs(np.mean(values)-summary["mean"][arm][key]) < 1e-12
                assert abs(np.std(values,ddof=0)-summary["seed_mean_std_ddof0"][arm][key]) < 1e-12
        delta = []
        for fold in folds:
            for key in keys:
                value = np.mean([r["delta_B_minus_A"][key] for r in records if r["fold"]==fold])
                assert abs(value-summary["fold_mean_paired_differences"][fold][key]) < 1e-12
            delta.append(summary["fold_mean_paired_differences"][fold]["balanced_accuracy"])
        assert abs(np.mean(delta)-summary["paired_ba_mean"]) < 1e-12
        assert abs(np.std(delta,ddof=1)-summary["paired_ba_fold_sd_ddof1"]) < 1e-12
        assert bool(abs(np.mean(delta)) <= np.std(delta,ddof=1)) == summary["descriptive_tie"]
        events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines(keepends=True) if line.endswith("\n")]
        assert any(e["event"]=="stage_completed" and e.get("stage")==stage for e in events)
        expected_fits = 45 if stage==1 else 15
        assert sum(e["event"]=="fit_completed" and e.get("stage")==stage for e in events)==expected_fits
        result = {"verified":True,"stage":stage,"paired_folds":15,"official_samples_per_seed":4921,"new_fit_count":expected_fits,"baseline_files_unchanged":True,"selection_excludes_outer_test":True,"mean_A":summary["mean"]["A"],"mean_B":summary["mean"]["B"],"descriptive_tie":summary["descriptive_tie"]}
        path = stage_root / "verification.json"
        if path.exists():
            assert json.loads(path.read_text(encoding="utf-8"))==result
        else:
            path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        results[str(stage)] = result
        print(f"PASS stage={stage}: raw labels, paired predictions, train-only selection and scores")
    if stages == list(NAMES):
        assert events[-1]["event"]=="run_completed"
        assert sum(e["event"]=="fit_completed" for e in events)==105
        (output / "verification.json").write_text(json.dumps({"verified":True,"stages":results,"new_fits":105,"all_stages_independent_against_original_baseline":True},indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--stage",type=int,choices=list(NAMES))
    args=parser.parse_args()
    verify(args.data.resolve(),args.output.resolve(),[args.stage] if args.stage else list(NAMES))
