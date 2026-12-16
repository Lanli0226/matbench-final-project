"""Select a learning rate on one inner split of a round-3 task, then repeat it with two more seeds.

Same budget as the MP gap runs: AdamW, batch 64, learning rates 0.001 and 0.0003 with seed 5910,
at most 80 epochs, patience 10 on the inner-validation main metric (MAE for regression, ROC-AUC
for classification), then seeds 5911 and 5912 at the selected rate. With --init, every fit starts
from the given weights instead of random ones (the post-hoc MP-to-experiment transfer).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare_neural_pilot import SPLIT_HASH
from prepare_neural_tasks import CLASSIFICATION, inner_validation, official_splits
from train_neural_pilot import atomic_write, run

TASKS = ("matbench_mp_is_metal", "matbench_expt_gap", "matbench_expt_is_metal")


def check_split(path, task, fold):
    train, _ = official_splits(task)[fold]
    with np.load(path, allow_pickle=False) as d:
        ids, is_val, y = d["ids"], d["is_val"], d["y"]
    labels = np.full(max(train) + 1, np.nan)
    labels[ids] = y
    expected = inner_validation(train, labels, task in CLASSIFICATION)
    if sorted(ids.tolist()) != sorted(train) or set(ids[is_val].tolist()) != expected:
        raise ValueError(f"Expected the complete {task} fold {fold} inner split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, choices=["transformer", "cgcnn"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--max-epochs", type=int, default=80, help="smoke tests only")
    parser.add_argument("--init", type=Path,
                        help="start every fit from these MP-trained weights (transfer learning)")
    args = parser.parse_args()
    if args.model == "cgcnn" and args.task != "matbench_mp_is_metal":
        parser.error("formula-only tasks have no structures for CGCNN")
    check_split(args.data, args.task, args.fold)
    torch.set_num_threads(2)
    kind = "classification" if args.task in CLASSIFICATION else "regression"
    key = "best_validation_roc_auc" if kind == "classification" else "best_validation_mae_eV"

    def fit(rate, seed):
        target = args.output / f"lr-{rate:g}" / f"seed-{seed}"
        print(f"{args.task} | {args.model} | learning rate {rate:g} | seed {seed}", flush=True)
        return run(args.data, target, args.model, args.device, epochs=args.max_epochs, batch_size=64,
                   save_every=100, learning_rate=rate, seed=seed, patience=10, task=kind,
                   init_weights=args.init)

    candidates = {rate: fit(rate, 5910) for rate in (0.001, 0.0003)}
    sign = -1 if kind == "classification" else 1
    selected = min(candidates, key=lambda rate: (sign * candidates[rate][key], rate))
    path = args.output / f"{args.model}-selection.json"
    selection = dict(task=args.task, model=args.model, fold=args.fold, split_sha256=SPLIT_HASH,
                     learning_rate=selected, selection_metric=key, max_epochs=args.max_epochs,
                     init_weights=str(args.init) if args.init else None,
                     candidates=candidates)
    atomic_write(path, lambda f: f.write(json.dumps(selection, indent=2).encode()))
    selection["repeats"] = {seed: fit(selected, seed) for seed in (5911, 5912)}
    atomic_write(path, lambda f: f.write(json.dumps(selection, indent=2).encode()))


if __name__ == "__main__":
    main()
