"""Score the locked round-3 models (MP gap, and the classification/expt tasks) on the official test folds.

Step 1 (build): one pass over the raw data builds periodic graphs for every official test ID,
with the same 8 A / 12-neighbour settings used for training, tagged by outer fold.
Step 2 (predict): for each fold directory, read <model>-selection.json, load the best
validation weights of the selected learning rate for seeds 5910-5912, and predict that fold's
test IDs. Writes per-material predictions and a JSON summary (MAE, RMSE per seed, seed mean/std,
and the 3-seed ensemble).
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from prepare_neural_pilot import RAW_HASH, SPLIT_HASH, neighbors

SEEDS = (5910, 5911, 5912)
SPLIT = Path(__file__).resolve().parents[1] / "matbench/matbench_v0.1_validation.json"


def build(raw, output):
    import ijson
    from pymatgen.core import Element

    started = perf_counter()
    for path, expected in ((raw, RAW_HASH), (SPLIT, SPLIT_HASH)):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected source: {path}")
    splits = json.loads(SPLIT.read_bytes())["splits"]["matbench_mp_gap"]
    fold_of = {}
    for k in range(5):
        for s in splits[f"fold_{k}"]["test"]:
            fold_of[int(s.rsplit("-", 1)[1])] = k
    ids, folds, labels, atoms, bonds, distances, offsets = [], [], [], [], [], [], [0]
    with gzip.open(raw) as stream:
        for i, (structure, y) in enumerate(ijson.items(stream, "data.item", use_float=True), 1):
            if i not in fold_of:
                continue
            sites = structure["sites"]
            z = [Element(s["species"][0]["element"]).Z for s in sites]
            idx, length, _ = neighbors(np.asarray(structure["lattice"]["matrix"], dtype=float),
                                       np.asarray([s["abc"] for s in sites]))
            atoms.extend(z)
            bonds.append(idx)
            distances.append(length)
            offsets.append(len(atoms))
            ids.append(i)
            folds.append(fold_of[i])
            labels.append(y)
    if set(ids) != set(fold_of):
        raise ValueError("Incomplete test coverage")
    np.savez_compressed(output, ids=ids, fold=np.array(folds, np.int8), is_val=np.zeros(len(ids), bool),
                        z=np.array(atoms, np.uint8), y=np.asarray(labels, np.float32), offsets=offsets,
                        neighbors=np.concatenate(bonds), dist=np.concatenate(distances))
    print(json.dumps(dict(test_materials=len(ids), per_fold=np.bincount(folds).tolist(),
                          seconds=round(perf_counter() - started, 1))))


def official_id(task, number):
    """Matbench IDs: mb-<task without matbench_, underscores as dashes>-<zero-padded row number>."""
    width = 6 if task.startswith("matbench_mp_") else 4
    return f"mb-{task.removeprefix('matbench_').replace('_', '-')}-{int(number):0{width}d}"


def classification_scores(y, prob):
    from train_neural_pilot import roc_auc
    truth, guess = y > 0.5, prob > 0.5
    recall = [float(np.mean(guess[truth])), float(np.mean(~guess[~truth]))]
    p = np.clip(prob, 1e-7, 1 - 1e-7)
    return dict(roc_auc=roc_auc(truth, prob), balanced_accuracy=float(np.mean(recall)),
                accuracy=float(np.mean(guess == truth)),
                bce=float(-np.mean(truth * np.log(p) + (~truth) * np.log(1 - p))))


def predict(test_npz, runs, device, out_dir, models=("transformer", "cgcnn"), constant_distance=False):
    import torch
    if constant_distance:
        from ablate_cgcnn_distance import constant_distance_batches
        constant_distance_batches()
    from train_neural_pilot import CrystalData, GapModel

    data = CrystalData(test_npz)
    fold = data.data["fold"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for spec in runs:
        k, run_dir = spec.split("=", 1)
        k, run_dir = int(k), Path(run_dir)
        rows = np.flatnonzero(fold == k)
        y = data.data["y"][rows]
        for model_kind in models:
            sel = json.loads((run_dir / f"{model_kind}-selection.json").read_text())
            if sel["fold"] != k or sel["split_sha256"] != SPLIT_HASH:
                raise ValueError(f"Selection does not match fold {k}: {run_dir}")
            lr = sel["learning_rate"]
            best_key = sel.get("selection_metric", "best_validation_mae_eV")
            classify = best_key == "best_validation_roc_auc"
            preds = {}
            for seed in SEEDS:
                d = run_dir / f"lr-{lr:g}" / f"seed-{seed}" / model_kind
                metrics = json.loads((d / "metrics.json").read_text())
                model = GapModel(model_kind).to(device)
                model.load_state_dict(torch.load(d / metrics["best_weights"], map_location=device,
                                                 weights_only=True))
                model.eval()
                out = []
                with torch.no_grad():
                    for group in np.array_split(rows, int(np.ceil(len(rows) / 256))):
                        args, _ = data.batch(group, model_kind, device)
                        out.append(model(*args).cpu().numpy())
                preds[seed] = np.concatenate(out).astype(np.float64)
                if classify:  # report metal probabilities; the ensemble averages probabilities
                    preds[seed] = 1 / (1 + np.exp(-preds[seed]))
            ens = np.mean([preds[s] for s in SEEDS], axis=0)
            if classify:
                scores = {s: classification_scores(y, preds[s]) for s in SEEDS}
                scores["ensemble"] = classification_scores(y, ens)
            mae = {s: float(np.mean(np.abs(preds[s] - y))) for s in SEEDS}
            rmse = {s: float(np.sqrt(np.mean((preds[s] - y) ** 2))) for s in SEEDS}
            tag = f"{run_dir.name}-{model_kind}"
            with (out_dir / f"{tag}-predictions.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["material_id", "fold", "y_true", *[f"seed_{s}" for s in SEEDS], "ensemble"])
                for j, r in enumerate(rows):
                    w.writerow([official_id(sel.get("task", "matbench_mp_gap"), data.data["ids"][r]), k, f"{y[j]:.6f}",
                                *[f"{preds[s][j]:.6f}" for s in SEEDS], f"{ens[j]:.6f}"])
            if classify:
                metrics = dict(task=sel.get("task"), scores_by_seed={s: scores[s] for s in SEEDS},
                               scores_ensemble=scores["ensemble"],
                               **{f"{name}_seed_{stat}": float(fn([scores[s][name] for s in SEEDS]))
                                  for name in ("roc_auc", "balanced_accuracy")
                                  for stat, fn in (("mean", np.mean),
                                                   ("std", lambda v: np.std(v, ddof=1)))})
            else:
                metrics = dict(
                    task=sel.get("task", "matbench_mp_gap"), mae_by_seed=mae, rmse_by_seed=rmse,
                    mae_seed_mean=float(np.mean(list(mae.values()))),
                    mae_seed_std=float(np.std(list(mae.values()), ddof=1)),
                    mae_ensemble=float(np.mean(np.abs(ens - y))),
                    rmse_ensemble=float(np.sqrt(np.mean((ens - y) ** 2))))
            summary.append(dict(
                fold=k, run_dir=str(run_dir), model=model_kind, learning_rate=lr, n_test=int(len(rows)),
                **metrics,
                **{best_key.replace("_eV", "") + "_by_seed":
                   {s: json.loads((run_dir / f"lr-{lr:g}" / f"seed-{s}" / model_kind
                                   / "metrics.json").read_text())[best_key] for s in SEEDS}},
                device=device, torch=torch.__version__))
            print(json.dumps(summary[-1]), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("raw", type=Path)
    b.add_argument("output", type=Path)
    p = sub.add_parser("predict")
    p.add_argument("test_npz", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--run", action="append", required=True, help="FOLD=RUN_DIR, repeatable")
    p.add_argument("--device", default="cuda")
    p.add_argument("--models", default="transformer,cgcnn")
    p.add_argument("--constant-distance", action="store_true",
                   help="score the CGCNN distance ablation (constant edge length)")
    args = parser.parse_args()
    if args.step == "build":
        if args.output.exists():
            parser.error(f"output already exists: {args.output}")
        build(args.raw, args.output)
    else:
        predict(args.test_npz, args.run, args.device, args.out_dir,
                models=tuple(args.models.split(",")), constant_distance=args.constant_distance)


if __name__ == "__main__":
    main()
