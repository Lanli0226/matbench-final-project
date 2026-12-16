"""Post-hoc metal decision rules chosen on inner validation, then applied once to the test folds.

For each MP fold and model, three rules decide "metal":
  classifier@0.5        mp_is_metal probability > 0.5 (the locked rule)
  classifier@tuned      probability > t, t maximising balanced accuracy on the fold's inner validation
  gap-regressor@tuned   predicted MP gap < t, t chosen the same way on the MP gap fold's inner validation
Each rule is applied per seed and to the 3-seed ensemble (mean probability or mean predicted gap).
The test table repeats the round-1 diagnostic bins: nonmetals predicted as metal by true gap.
Every material is scored once (out of fold), so the two tasks' different official splits still
cover the same 106,113 materials.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare_neural_tasks import inner_validation, official_splits
from train_neural_pilot import CrystalData, GapModel

SEEDS = ("5910", "5911", "5912")
BINS = (("0 < gap <= 0.5 eV", 0.0, 0.5), ("0.5 < gap <= 3 eV", 0.5, 3.0), ("gap > 3 eV", 3.0, np.inf))


def outputs(data, rows, run_dir, kind, device):
    sel = json.loads((run_dir / f"{kind}-selection.json").read_text())
    lr = sel["learning_rate"]
    result = {}
    for seed in SEEDS:
        d = run_dir / f"lr-{lr:g}" / f"seed-{seed}" / kind
        metrics = json.loads((d / "metrics.json").read_text())
        model = GapModel(kind).to(device)
        model.load_state_dict(torch.load(d / metrics["best_weights"], map_location=device, weights_only=True))
        model.eval()
        out = []
        with torch.no_grad():
            for group in np.array_split(rows, int(np.ceil(len(rows) / 256))):
                args, _ = data.batch(group, kind, device)
                out.append(model(*args).cpu().numpy())
        result[seed] = np.concatenate(out).astype(np.float64)
    return sel, result


def balanced_accuracy(truth, guess):
    return (np.mean(guess[truth]) + np.mean(~guess[~truth])) / 2


def best_threshold(truth, score):
    """Score is 'more metallic when larger'. Midpoints between sorted unique scores."""
    values = np.unique(score)
    cuts = np.r_[values[0] - 1, (values[1:] + values[:-1]) / 2] if len(values) > 1 else values
    if len(cuts) > 2000:
        cuts = np.quantile(score, np.linspace(0, 1, 2001))
    scores = [balanced_accuracy(truth, score > c) for c in cuts]
    return float(cuts[int(np.argmax(scores))])


def rule_scores(raw, classifier):
    """Metallic-when-larger scores per seed plus the ensemble."""
    if classifier:
        s = {k: 1 / (1 + np.exp(-v)) for k, v in raw.items()}
    else:
        s = {k: -v for k, v in raw.items()}  # smaller predicted gap = more metallic
    s["ensemble"] = np.mean([s[k] for k in SEEDS], axis=0)
    return s


def collect(task, test_npz, run_dirs, kind, device):
    """Per material (by number): test decisions for each rule, keyed by seed/ensemble."""
    data = CrystalData(test_npz)
    ids = data.data["ids"].astype(int)
    row_of = {i: r for r, i in enumerate(ids)}
    gap_or_metal = data.data["y"].astype(float)
    labels = np.full(ids.max() + 1, np.nan)
    labels[ids] = gap_or_metal
    classifier = task == "matbench_mp_is_metal"
    metal_label = labels > 0.5 if classifier else labels == 0
    rules = ("classifier@0.5", "classifier@tuned") if classifier else ("gap-regressor@tuned",)
    decisions = {r: {} for r in rules}
    thresholds = {r: {} for r in rules}
    for k, run_dir in run_dirs.items():
        train, test = official_splits(task)[k]
        val = sorted(inner_validation(train, labels, classifier))
        val_rows = np.array([row_of[i] for i in val])
        test_rows = np.flatnonzero(data.data["fold"] == k)
        _, val_raw = outputs(data, val_rows, run_dir, kind, device)
        _, test_raw = outputs(data, test_rows, run_dir, kind, device)
        val_s, test_s = rule_scores(val_raw, classifier), rule_scores(test_raw, classifier)
        for r in rules:
            for key in val_s:
                t = 0.5 if r == "classifier@0.5" else best_threshold(metal_label[val], val_s[key])
                thresholds[r].setdefault(key, {})[k] = t
                decisions[r].setdefault(key, {}).update(zip(ids[test_rows].tolist(), test_s[key] > t))
    return decisions, thresholds


def table(decisions, gap):
    """gap: material number -> true MP gap."""
    out = {}
    for rule, by_key in decisions.items():
        out[rule] = {}
        for key, decided in by_key.items():
            nums = np.array(sorted(decided))
            guess = np.array([decided[i] for i in nums])
            g = np.array([gap[i] for i in nums])
            truth = g == 0
            entry = dict(materials=len(nums), balanced_accuracy=float(balanced_accuracy(truth, guess)),
                         metal_recall=float(np.mean(guess[truth])), bins={})
            for label, lo, hi in BINS:
                group = ~truth & (g > lo) & (g <= hi)
                entry["bins"][label] = dict(nonmetals=int(group.sum()), predicted_metal=int(guess[group].sum()),
                                            rate=float(np.mean(guess[group])))
            out[rule][key] = entry
        seeds = [out[rule][s] for s in SEEDS]
        out[rule]["seed_mean"] = dict(
            balanced_accuracy=float(np.mean([e["balanced_accuracy"] for e in seeds])),
            balanced_accuracy_sd=float(np.std([e["balanced_accuracy"] for e in seeds], ddof=1)),
            metal_recall=float(np.mean([e["metal_recall"] for e in seeds])),
            bins={b: dict(rate=float(np.mean([e["bins"][b]["rate"] for e in seeds])),
                          rate_sd=float(np.std([e["bins"][b]["rate"] for e in seeds], ddof=1)))
                  for b, _, _ in BINS})
    return out


def parse_runs(specs):
    return {int(s.split("=", 1)[0]): Path(s.split("=", 1)[1]) for s in specs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metal-test", type=Path, required=True, help="mp_is_metal test_all.npz")
    parser.add_argument("--gap-test", type=Path, required=True, help="mp_gap test_all.npz")
    parser.add_argument("--metal-run", action="append", required=True, help="FOLD=RUN_DIR (mp_is_metal)")
    parser.add_argument("--gap-run", action="append", required=True, help="FOLD=RUN_DIR (mp_gap)")
    parser.add_argument("--models", default="transformer,cgcnn")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with np.load(args.gap_test, allow_pickle=False) as d:
        gap = dict(zip(d["ids"].astype(int).tolist(), d["y"].astype(float).tolist()))
    report = {}
    for kind in args.models.split(","):
        decisions, thresholds = collect("matbench_mp_is_metal", args.metal_test, parse_runs(args.metal_run),
                                        kind, args.device)
        reg, reg_t = collect("matbench_mp_gap", args.gap_test, parse_runs(args.gap_run), kind, args.device)
        decisions.update(reg)
        thresholds.update(reg_t)
        report[kind] = dict(thresholds=thresholds, test=table(decisions, gap))
        print(kind, json.dumps({r: v["seed_mean"] for r, v in report[kind]["test"].items()}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
