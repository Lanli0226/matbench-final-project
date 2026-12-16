"""Independently rescore round-two predictions, splits, selections and missed materials."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.model_selection import GroupKFold

from audit_band_gaps import ROOT, official_rows
from train_screening import GAP_HASH, SPLITS_PATH


def verify(run, data, original):
    if not __debug__:
        raise RuntimeError("Run this verification with Python assertions enabled")
    rows = official_rows(data, GAP_HASH)
    ref = pd.DataFrame(rows, columns=["formula", "target"], index=[f"mb-expt-gap-{i:04}" for i in range(1, len(rows)+1)])
    ref["system"] = ["-".join(sorted(e.symbol for e in Composition(f))) for f in ref.formula]
    groups = ref.system.to_numpy()
    official = json.loads(SPLITS_PATH.read_text())["splits"]["matbench_expt_gap"]
    fold_ids = {("official", name): set(record["test"]) for name, record in official.items()}
    for i, (train, test) in enumerate(GroupKFold(5).split(ref, groups=groups)):
        assert set(groups[train]).isdisjoint(groups[test])
        fold_ids["element_system", f"fold_{i}"] = set(ref.index[test])

    result = json.loads((run / "summary.json").read_text())
    for row in result["inner_selection"]:
        selected = 15 if row["hits_leaves15"] >= row["hits_leaves31"] else 31
        assert row["selected"] == selected
    predictions = pd.read_csv(run / "oof.csv.gz", float_precision="round_trip")
    saved_misses = pd.read_csv(run / "wide_misses.csv.gz")
    keys = ["regime", "fold", "seed", "mode"]
    metrics_by_key = {tuple(r[k] for k in keys):r for r in result["fold_metrics"]}
    assert len(metrics_by_key) == 60 and len(predictions) == 4604*2*2*3
    flips = {arm: {"scores": 0, "ranks": 0} for arm in ("A", "B")}
    previous_mismatches = {arm: {"scores": 0, "ranks": 0} for arm in ("A", "B")}
    previous = {f: pd.read_csv(original / f / "predictions.csv", float_precision="round_trip").set_index("id") for f in official}
    per_material = []
    baseline = predictions[predictions.seed == 5910].set_index(["regime", "fold", "mode", "id"]).sort_index()
    for key, df in predictions.groupby(keys):
        regime, fold, seed, mode = key
        df = df.set_index("id")
        assert df.index.is_unique and set(df.index) == fold_ids[regime, fold]
        raw = ref.loc[df.index]
        assert all(np.array_equal(raw[k], df[k]) for k in ("formula", "target", "system"))
        wide = df.target > 3
        slots = math.ceil(len(df)*0.10)
        metrics = metrics_by_key[key]
        assert metrics["slots"] == slots and metrics["wide"] == wide.sum()
        ref_seed = baseline.loc[(regime, fold, mode)].loc[df.index]
        for arm, sc, prior in (("A","score_A","predicted_gap_A_eV"), ("B","probability_B","probability_wide_B")):
            rank = f"rank_{arm}"
            ranked = df.reset_index().sort_values([sc, "id"], ascending=[False, True])
            assert np.array_equal(ranked[rank], np.arange(1, len(df)+1))
            assert int((wide & (df[rank] <= slots)).sum()) == metrics[f"hits_{arm}"]
            if seed != 5910:
                for kind, column in (("scores", sc), ("ranks", rank)):
                    count = int((df[column] != ref_seed[column]).sum())
                    flips[arm][kind] += count
                    assert (count == 0) == metrics[f"equal_{kind}_to_seed5910_{arm}"]
            if regime == "official" and mode == "fixed" and seed == 5910:
                prev = previous[fold].loc[df.index]
                previous_mismatches[arm]["scores"] += int((prev[prior] != df[sc]).sum())
                previous_mismatches[arm]["ranks"] += int((prev[rank] != df[rank]).sum())
        assert metrics["B_minus_A"] == metrics["hits_B"]-metrics["hits_A"]
        assert math.isclose(np.mean(abs(df.target-df.score_A)), metrics["MAE_A_eV"])
        positives = df[wide].copy()
        a, b = positives.rank_A <= slots, positives.rank_B <= slots
        positives["category"] = np.select([a & b, a, b], ["both_hit","A_only","B_only"], default="both_missed")
        for name in ("both_hit","A_only","B_only","both_missed"):
            assert metrics[name] == sum(positives.category == name)
        per_material.append(positives[positives.category != "both_hit"].reset_index())

    cases = pd.concat(per_material, ignore_index=True)
    sort = keys + ["id"]
    cols = sort + ["formula","system","target","category","rank_A","rank_B"]
    pd.testing.assert_frame_equal(cases[cols].sort_values(sort).reset_index(drop=True),
                                  saved_misses[cols].sort_values(sort).reset_index(drop=True), check_exact=False)
    aggregates = []
    for (regime, mode, seed), fold_scores in pd.DataFrame(result["fold_metrics"]).groupby(["regime","mode","seed"]):
        totals = fold_scores[["wide","slots","hits_A","hits_B","B_minus_A","A_only","B_only","both_missed"]].sum()
        agg = {"regime":regime,"mode":mode,"seed":int(seed), **{k:int(v) for k,v in totals.items()}}
        for k in ("hits_A","hits_B","B_minus_A"):
            agg[f"{k}_five_folds"] = fold_scores[k].tolist()
            agg[f"{k}_fold_sd"] = float(fold_scores[k].std(ddof=0))
        agg["mean_fold_mae_A_eV"] = float(fold_scores.MAE_A_eV.mean())
        aggregates.append(agg)
    size = ref.system.value_counts()
    examples = []
    for (regime, category), sub in cases[(cases["mode"] == "tuned") & (cases.seed == 5910)].groupby(["regime","category"]):
        # A reproducible typical case: measured gap closest to the category median, then lowest ID.
        r = sub.assign(distance=abs(sub.target-sub.target.median())).sort_values(["distance","id"]).iloc[0]
        examples.append(dict(regime=regime, category=category, id=r.id, formula=r.formula, fold=r.fold,
                             gap_eV=float(r.target), rank_A=int(r.rank_A), rank_B=int(r.rank_B)))
    return dict(prediction_rows=len(predictions), material_ids=len(ref), systems=len(size), singleton_systems=int((size==1).sum()),
                largest_system_rows=int(size.max()), largest_systems=size[size==size.max()].index.tolist(),
                cross_seed_differences=flips, original_differences=previous_mismatches, aggregates=aggregates,
                representative_materials=examples, misses_rows_checked=len(saved_misses))


def plot_paired_hits(aggregates, path):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), sharey=True, layout="constrained")
    for axis, (regime, title) in zip(axes, (("official", "Official five folds"), ("element_system", "Held-out element systems"))):
        rows = {r["mode"]: r["B_minus_A_five_folds"] for r in aggregates if r["regime"] == regime and r["seed"] == 5910}
        x = np.arange(5)
        axis.axhline(0, color="#48505b", linewidth=1)
        for offset, mode, color, label in ((-.15,"fixed","#507997","Fixed 31 leaves"), (.15,"tuned","#a95125","Inner-selected leaves")):
            axis.bar(x+offset, rows[mode], width=.29, color=color, label=label)
        axis.set(xticks=x, xlabel="Outer fold", title=title)
        axis.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("More wide-gap materials retrieved by B\n(B hits minus A hits)")
    axes[1].legend(frameon=False, loc="best", fontsize=8)
    fig.suptitle("Does ranking by wide-gap probability retrieve more targets?", fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    base = ROOT / "final_project"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=base / "runs/screening-round2")
    parser.add_argument("--data", type=Path, default=base / "work/data/matbench_expt_gap.json.gz")
    parser.add_argument("--original", type=Path, default=base / "runs/official-v1")
    parser.add_argument("--figure", type=Path, help="Optional per-fold paired-hit plot")
    args = parser.parse_args()
    verified = verify(args.run, args.data, args.original)
    if args.figure:
        plot_paired_hits(verified["aggregates"], args.figure)
    print(json.dumps(verified, indent=2, allow_nan=False))
