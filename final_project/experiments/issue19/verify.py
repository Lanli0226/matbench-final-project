"""Independent evaluator for issue 19. Does not import training or model modules."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

TASKS = ("mp_gap", "mp_is_metal")
VIEWS = {"C132": 132, "S146": 146}
BIN_NAMES = ("zero", "0_to_0.5", "0.5_to_3", "above_3")
BOOT_SEED = 20261211
BOOT_DRAWS = 4000


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_artifacts(dataset, freeze_path, inputs, complete=True):
    manifest = dataset / "manifest.json"
    freeze = load_json(freeze_path)
    if sha(manifest) != freeze["dataset_manifest_sha256"]:
        raise ValueError("Input manifest differs from freeze")
    for path, digest in load_json(manifest)["files"].items():
        if sha(dataset / path) != digest:
            raise ValueError(f"Frozen input hash mismatch {path}")
    with np.load(dataset / "targets.npz", allow_pickle=False) as data:
        truth = {name: data[name] for name in TASKS}
        _, groups = np.unique(data["element_groups"], return_inverse=True)
    with np.load(dataset / "folds.npz", allow_pickle=False) as data:
        all_folds = {name: data[name] for name in data.files}
    job_keys = {(t, v, f) for t in TASKS for v in VIEWS for f in range(5)}
    collection = {}
    for root in inputs:
        for receipt in root.glob("*/*/fold_*/receipt.json"):
            path = receipt.parent
            task, view, fold = (*path.parts[-3:-1], int(path.name.removeprefix("fold_")))
            key = (task, view, fold)
            if key not in job_keys or key in collection:
                raise ValueError(f"Unexpected or duplicated job {key}")
            record = load_json(receipt)
            spec = record["settings"]
            train = all_folds[f"{task}_{fold}_train"]
            test = all_folds[f"{task}_{fold}_test"]
            np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(truth[task])))
            original_n = len(train)
            config = freeze["settings"][task]
            if n := config.get("context_cap"):
                rng = np.random.default_rng(config["sampling_seed"] + fold)
                train = np.sort(rng.choice(train, size=n, replace=False))
            if spec != dict(task=task, view=view, width=VIEWS[view], seed=freeze["model_seed"], fold=fold,
                            context=len(train), train_rows=original_n, test_rows=len(test),
                            train_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                            freeze_sha256=sha(freeze_path), config=config):
                raise ValueError(f"Training receipt differs from freeze for {key}")
            file = path / "predictions.csv.gz"
            if sha(file) != record["pred_sha256"]:
                raise ValueError(f"Prediction digest mismatch for {key}")
            with gzip.open(file, "rt", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            prefix = "mb-" + task.replace("_", "-") + "-"
            actual_rows = [int(r["row"]) for r in rows]
            np.testing.assert_array_equal(actual_rows, test)
            np.testing.assert_array_equal([r["id"] for r in rows], [f"{prefix}{int(x)+1:06d}" for x in test])
            np.testing.assert_array_equal([float(r["target"]) for r in rows], truth[task][test])
            pred = np.array([float(r["prediction_raw"]) for r in rows])
            if not np.isfinite(pred).all() or task == "mp_is_metal" and ((pred < 0) | (pred > 1)).any():
                raise ValueError(f"Invalid predictions for {key}")
            collection[key] = (test, pred, record)
    if complete and set(collection) != job_keys:
        raise ValueError(f"Official scoring requires all 20 jobs; missing {sorted(job_keys - set(collection))}")
    if complete:
        for t in TASKS:
            for v in VIEWS:
                tests = np.concatenate([collection[t, v, f][0] for f in range(5)])
                np.testing.assert_array_equal(np.sort(tests), np.arange(len(truth[t])))
    return collection, truth, groups


def metric_row(task, y, raw, gap):
    masks = [gap == 0, (gap > 0) & (gap <= .5), (gap > .5) & (gap <= 3), gap > 3]
    if task == "mp_gap":
        pred = raw.clip(0)
        err = np.abs(y - pred)
        metrics = {"mae": float(err.mean()), "rmse": float(np.sqrt(np.mean(err ** 2)))}
        slices = {name: {"n": int(mask.sum()), "mae": float(err[mask].mean()) if mask.any() else None,
                         "mae_contribution": float(err[mask].sum() / len(err))}
                  for name, mask in zip(BIN_NAMES, masks, strict=True)}
    else:
        decision = raw > .5
        metrics = dict(auc=roc_auc_score(y, raw), ba=balanced_accuracy_score(y, decision),
                       brier=brier_score_loss(y, raw))
        slices = {}
        for name, mask in zip(BIN_NAMES, masks, strict=True):
            nonmetal = mask & ~y.astype(bool)
            n = int(nonmetal.sum())
            errors = int(np.sum(decision & nonmetal))
            slices[name] = dict(n_total=int(mask.sum()), n_nonmetal=n, false_metal=errors,
                                nonmetal_false_positive_rate=errors / n if n else None)
    return {k: float(v) for k, v in metrics.items()}, slices


def bootstrap(collection, y, groups, draws=BOOT_DRAWS):
    g = int(groups.max()) + 1
    rng = np.random.default_rng(BOOT_SEED)
    metric = {"mp_gap": ("mae",), "mp_is_metal": ("auc", "ba")}
    sums = {t: {k: np.zeros(draws) for k in metric[t]} for t in TASKS}
    # One common weight vector per element set, reused across both variants and all folds.
    for lo in range(0, draws, 32):
        hi = min(lo + 32, draws)
        w = rng.multinomial(g, np.full(g, 1 / g), size=hi - lo)
        for task in TASKS:
            for f in range(5):
                test, c, _ = collection[task, "C132", f]
                other, s, _ = collection[task, "S146", f]
                np.testing.assert_array_equal(other, test)
                label = y[task][test]
                index = groups[test]
                if task == "mp_gap":
                    den = w @ np.bincount(index, minlength=g)
                    diff = np.abs(s.clip(0) - label) - np.abs(c.clip(0) - label)
                    sums[task]["mae"][lo:hi] += ((w @ np.bincount(index, weights=diff, minlength=g)) / den) / 5
                else:
                    pos = label.astype(bool)
                    den_p = w @ np.bincount(index[pos], minlength=g)
                    den_n = w @ np.bincount(index[~pos], minlength=g)
                    for sign, p in ((-1, c), (1, s)):
                        hit = (p > .5) == pos
                        tpr = (w @ np.bincount(index[pos & hit], minlength=g)) / den_p
                        tnr = (w @ np.bincount(index[~pos & hit], minlength=g)) / den_n
                        sums[task]["ba"][lo:hi] += sign * (tpr + tnr) / 10
                        order = np.argsort(p, kind="stable")
                        start = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
                        wp = w[:, index[order]]
                        tp = np.add.reduceat(wp * pos[order], start, axis=1)
                        fp = np.add.reduceat(wp * ~pos[order], start, axis=1)
                        area = np.sum(tp * (np.cumsum(fp, axis=1) - .5 * fp), axis=1)
                        sums[task]["auc"][lo:hi] += sign * area / (den_p * den_n) / 5
    if not all(np.isfinite(arr).all() for scores in sums.values() for arr in scores.values()):
        raise ValueError("Bootstrap contains a draw without a valid denominator")
    return {t: {m: np.quantile(values, [.025, .975]).tolist() for m, values in sums[t].items()} for t in TASKS}


def evaluate(dataset, freeze, run_dirs, output):
    collection, y, groups = audit_artifacts(dataset, freeze, run_dirs)
    vals = {}
    for (task, view, f), (ids, pred, receipt) in sorted(collection.items()):
        scores, slices = metric_row(task, y[task][ids], pred, y["mp_gap"][ids])
        vals.setdefault(task, {}).setdefault(view, []).append(dict(fold=f, metrics=scores, slices=slices,
            fit_s=receipt["fit_s"], predict_s=receipt["predict_s"], peak_vram=receipt["peak_vram"],
            peak_ram_kib=receipt["peak_ram_kib"]))
    intervals = bootstrap(collection, y, groups)
    summary = {}
    for t in TASKS:
        summary[t] = {}
        for view in VIEWS:
            summary[t][view] = {}
            for metric in vals[t][view][0]["metrics"]:
                values = [r["metrics"][metric] for r in vals[t][view]]
                summary[t][view][metric] = dict(mean=float(np.mean(values)), fold_sd=float(np.std(values, ddof=1)))
        d = {}
        for metric in vals[t]["C132"][0]["metrics"]:
            diff = [s["metrics"][metric] - c["metrics"][metric]
                    for c, s in zip(vals[t]["C132"], vals[t]["S146"], strict=True)]
            d[metric] = dict(folds=diff, mean=float(np.mean(diff)), fold_sd=float(np.std(diff, ddof=1)),
                             ci95=intervals[t].get(metric), improved_folds=sum(v > 0 if metric in {"auc","ba"} else v < 0
                                                                               for v in diff))
        summary[t]["S146_minus_C132"] = d
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps({"jobs":len(collection), "folds":vals, "results":summary,
                                                    "bootstrap":dict(seed=BOOT_SEED, draws=BOOT_DRAWS)},
                                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "freeze", "out"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    cli.add_argument("--run", required=True, action="append", type=Path)
    opt = cli.parse_args()
    evaluate(opt.dataset, opt.freeze, opt.run, opt.out)
