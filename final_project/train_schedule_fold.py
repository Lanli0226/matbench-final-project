"""Retrain one MP gap fold with a cosine learning-rate schedule (post-hoc improvement, fixed spec).

Spec fixed before training (2026-12-10): both models, seeds 5910-5912, the learning rate each fold's
main run selected on inner validation (no new selection), AdamW, batch 64, cosine decay from that
rate to 0 over 150 epochs, early stopping with patience 30 on inner-validation MAE, best-validation
weights kept. Written in the layout evaluate_mp_gap_test.py reads.
"""
import argparse
import json
from pathlib import Path

import torch

from prepare_neural_pilot import SPLIT_HASH
from train_mp_gap_fold0 import check_split
from train_neural_pilot import atomic_write, run

EPOCHS, PATIENCE = 150, 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=["transformer", "cgcnn"])
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--learning-rate", type=float, required=True,
                        help="the rate the fold's main run selected")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--max-epochs", type=int, default=EPOCHS, help="smoke tests only")
    args = parser.parse_args()
    check_split(args.data, args.fold)
    torch.set_num_threads(2)
    rate = args.learning_rate
    repeats = {}
    for seed in (5910, 5911, 5912):
        print(f"{args.model} | cosine from {rate:g} | seed {seed}", flush=True)
        repeats[seed] = run(args.data, args.output / f"lr-{rate:g}" / f"seed-{seed}", args.model,
                            args.device, epochs=args.max_epochs, batch_size=64, save_every=100,
                            learning_rate=rate, seed=seed, patience=PATIENCE, schedule="cosine")
    selection = dict(task="matbench_mp_gap", model=args.model, fold=args.fold, split_sha256=SPLIT_HASH,
                     learning_rate=rate, selection_metric="best_validation_mae_eV",
                     rule=dict(schedule="cosine", max_epochs=args.max_epochs, patience=PATIENCE,
                               learning_rate="selected by the fold's main run", post_hoc=True),
                     repeats=repeats)
    atomic_write(args.output / f"{args.model}-selection.json",
                 lambda f: f.write(json.dumps(selection, indent=2).encode()))


if __name__ == "__main__":
    main()
