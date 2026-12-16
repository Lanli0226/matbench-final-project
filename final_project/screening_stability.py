"""Nested fixed-budget wide-gap screening on official and element-system-held-out folds."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from pymatgen.core import Composition
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

from train_screening import COMMON, GAP_HASH, SHORTLIST_FRACTION, SPLITS_HASH, THRESHOLD_EV, load_inputs, ranks


BASE = Path(__file__).resolve().parent
SEEDS = (5910, 5911, 5912)
LEAVES = (15, 31)


def fit_predict(arm, leaves, seed, X_train, y_train, X_test):
    params = dict(COMMON, random_state=seed, max_leaf_nodes=leaves)
    if arm == "A":
        return HistGradientBoostingRegressor(loss="squared_error", **params).fit(X_train, y_train).predict(X_test)
    model = HistGradientBoostingClassifier(loss="log_loss", **params).fit(X_train, y_train > THRESHOLD_EV)
    return model.predict_proba(X_test)[:, 1]


def shortlist(rank):
    return rank <= math.ceil(len(rank) * SHORTLIST_FRACTION)


def score_candidates(seed, X, y, ids, splits):
    totals = {arm: {leaves: 0 for leaves in LEAVES} for arm in ("A", "B")}
    for train, val in splits:
        X_train, y_train, X_val = X[train], y[train], X[val]
        for arm, by_leaves in totals.items():
            for leaves in LEAVES:
                pred = fit_predict(arm, leaves, seed, X_train, y_train, X_val)
                sel = shortlist(ranks(pred, ids[val]))
                by_leaves[leaves] += int(sum(y[val][sel] > THRESHOLD_EV))
    return totals


def load_original(path, fold, test_ids):
    with (path / fold / "predictions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [r["id"] for r in rows] != list(test_ids):
        raise ValueError(f"{fold}: original test IDs differ")
    return {arm: (np.array([float(r[column]) for r in rows]), np.array([int(r[f"rank_{arm}"]) for r in rows]))
            for arm, column in (("A", "predicted_gap_A_eV"), ("B", "probability_wide_B"))}


def compare(test_ids, formulas, systems, truth, outputs, ref, regime, fold, seed, writer, misses):
    records = []
    wide = truth > THRESHOLD_EV
    for mode in ("fixed", "tuned"):
        a, ra = outputs[mode, "A"]
        b, rb = outputs[mode, "B"]
        selected_a, selected_b = shortlist(ra), shortlist(rb)
        hits_a, hits_b = int(sum(wide & selected_a)), int(sum(wide & selected_b))
        counts = {"A_only": 0, "B_only": 0, "both_missed": 0, "both_hit": 0}
        for i, material_id in enumerate(test_ids):
            writer.writerow((regime, fold, seed, mode, material_id, formulas[i], systems[i], truth[i], a[i], b[i], ra[i], rb[i]))
            if wide[i]:
                category = (("both_hit" if selected_b[i] else "A_only") if selected_a[i]
                            else ("B_only" if selected_b[i] else "both_missed"))
                counts[category] += 1
                if category != "both_hit":
                    misses.writerow((regime, fold, seed, mode, category, material_id, formulas[i], systems[i], truth[i], ra[i], rb[i]))
        metrics = dict(regime=regime, fold=fold, seed=seed, mode=mode, test_rows=len(truth), wide=int(sum(wide)),
                       slots=int(sum(selected_a)), hits_A=hits_a, hits_B=hits_b, B_minus_A=hits_b - hits_a,
                       MAE_A_eV=float(np.mean(np.abs(a-truth))), **counts)
        for arm, pair in (("A", (a, ra)), ("B", (b, rb))):
            pred0, rank0 = ref[mode, arm]
            metrics[f"equal_scores_to_seed5910_{arm}"] = bool(np.array_equal(pair[0], pred0))
            metrics[f"equal_ranks_to_seed5910_{arm}"] = bool(np.array_equal(pair[1], rank0))
        records.append(metrics)
    return records


def run(data, features, original, out):
    ids, formulas, X, y, official = load_inputs(data, features)
    groups = np.array(["-".join(sorted(str(el) for el in Composition(f).elements)) for f in formulas])
    official = [(fold, np.array(tr), np.array(te)) for fold, (tr, te) in official.items()]
    grouped = [(f"fold_{i}", tr, te) for i, (tr, te) in enumerate(GroupKFold(5).split(X, groups=groups))]
    out.mkdir(parents=True, exist_ok=False)
    with (out / "events.jsonl").open("x", buffering=1) as log:
        def event(kind, **details):
            line = json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(), event=kind, **details), allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)

        event("started", python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, seeds=SEEDS,
              parameters=COMMON, leaves=LEAVES, inner_folds=3, threads=1, groups=len(set(groups)), threshold_eV=THRESHOLD_EV,
              shortlist_fraction=SHORTLIST_FRACTION, gap_sha256=GAP_HASH, official_splits_sha256=SPLITS_HASH,
              features_sha256=hashlib.sha256(features.read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        records, selections, split_data, originals = [], [], [], []
        try:
            with threadpool_limits(limits=1), gzip.open(out / ".oof.partial", "wt", newline="") as oof_file, gzip.open(out / ".misses.partial", "wt", newline="") as miss_file:
                wr, mw = csv.writer(oof_file), csv.writer(miss_file)
                wr.writerow("regime fold seed mode id formula system target score_A probability_B rank_A rank_B".split())
                mw.writerow("regime fold seed mode category id formula system target rank_A rank_B".split())
                for regime, folds in (("official", official), ("element_system", grouped)):
                    for fold, train, test in folds:
                        g_train = groups[train]
                        shared = len(set(g_train) & set(groups[test]))
                        if regime == "element_system" and shared:
                            raise ValueError("Groups overlap between outer train and test")
                        X_train, y_train, X_test = X[train], y[train], X[test]
                        if regime == "official":
                            inner = list(KFold(3, shuffle=True, random_state=5910).split(X_train))
                        else:
                            inner = list(GroupKFold(3).split(X_train, groups=g_train))
                        inner_checks = []
                        for it, iv in inner:
                            overlap = len(set(g_train[it]) & set(g_train[iv]))
                            if regime == "element_system" and overlap:
                                raise ValueError("Groups overlap between inner train and validation")
                            inner_checks.append(dict(validation_rows=len(iv), slots=math.ceil(len(iv)*SHORTLIST_FRACTION),
                                                     wide=int(sum(y_train[iv] > THRESHOLD_EV)), shared_systems=overlap))
                        split_data.append(dict(regime=regime, fold=fold, training_rows=len(train), test_rows=len(test),
                                               training_systems=len(set(g_train)), test_systems=len(set(groups[test])),
                                               shared_systems=shared, inner=inner_checks))
                        ref = {}
                        for seed in SEEDS:
                            event("outer_seed_started", regime=regime, fold=fold, seed=seed)
                            scores = score_candidates(seed, X_train, y_train, ids[train], inner)
                            outputs = {}
                            for arm, candidates in scores.items():
                                best = max(LEAVES, key=lambda n: (candidates[n], -n))
                                selections.append(dict(regime=regime, fold=fold, seed=seed, arm=arm,
                                                       hits_leaves15=candidates[15], hits_leaves31=candidates[31], selected=best))
                                for leaves in sorted({31, best}):
                                    pred = fit_predict(arm, leaves, seed, X_train, y_train, X_test)
                                    rank = ranks(pred, ids[test])
                                    if leaves == 31:
                                        outputs["fixed", arm] = pred, rank
                                    if leaves == best:
                                        outputs["tuned", arm] = pred, rank
                            if seed == SEEDS[0]:
                                ref = outputs.copy()
                                if regime == "official":
                                    prior = load_original(original, fold, ids[test])
                                    for arm, (pp, pr) in prior.items():
                                        a, r = outputs["fixed", arm]
                                        originals.append(dict(fold=fold, arm=arm, identical_scores=bool(np.array_equal(a, pp)),
                                                              identical_ranks=bool(np.array_equal(r, pr)), max_abs_delta=float(np.max(np.abs(a-pp)))))
                            result = compare(ids[test], formulas[test], groups[test], y[test], outputs, ref, regime, fold, seed, wr, mw)
                            records.extend(result)
                            event("outer_seed_finished", regime=regime, fold=fold, seed=seed,
                                  fixed_difference=result[0]["B_minus_A"], tuned_difference=result[1]["B_minus_A"])
            (out / ".oof.partial").rename(out / "oof.csv.gz")
            (out / ".misses.partial").rename(out / "wide_misses.csv.gz")
            summary = dict(system_count=len(set(groups)), splits=split_data, fold_metrics=records,
                           inner_selection=selections, original_check=originals)
            (out / ".summary.partial").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
            (out / ".summary.partial").rename(out / "summary.json")
            event("completed", fold_seed_runs=len(records)//2, predictions=len(ids)*2*len(SEEDS)*2)
        except BaseException as exc:
            event("failed", reason=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "work/data/matbench_expt_gap.json.gz")
    parser.add_argument("--features", type=Path, default=BASE / "work/magpie/features.npz")
    parser.add_argument("--original", type=Path, default=BASE / "runs/official-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.features, args.original, args.output)
