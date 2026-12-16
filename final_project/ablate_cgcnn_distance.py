"""CGCNN distance ablation for MP band gap (round-3 plan, item "距離消融").

Same neighbour lists, same model and training budget as the main CGCNN runs, but every valid edge
gets the same constant length, so the Gaussian distance expansion carries no geometric
information. Padding edges (distance 0) stay masked exactly as before. The learning rate is the
one each fold already selected for the main CGCNN (no new search); 80 epochs, patience 10.
"""
import argparse
import json
from pathlib import Path

import torch

import train_neural_pilot as tnp
from prepare_neural_pilot import SPLIT_HASH
from train_mp_gap_fold0 import check_split

CONSTANT_ANGSTROM = 4.0
SEEDS = (5910, 5911, 5912)


def constant_distance_batches():
    """Patch CrystalData.batch so CGCNN sees a constant edge length on every real edge."""
    original = tnp.CrystalData.batch
    if getattr(original, "constant_distance", False):
        return

    def batch(self, rows, kind, device):
        args, y = original(self, rows, kind, device)
        if kind == "cgcnn":
            z, counts, idx, dist = args
            dist = torch.where(dist > 0, torch.full_like(dist, CONSTANT_ANGSTROM), dist)
            args = (z, counts, idx, dist)
        return args, y

    batch.constant_distance = True
    tnp.CrystalData.batch = batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("main_run", type=Path, help="main 80-epoch run directory of this fold")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append",
                        help="repeatable; default all three seeds")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    check_split(args.data, args.fold)
    torch.set_num_threads(2)
    constant_distance_batches()
    sel = json.loads((args.main_run / "cgcnn-selection.json").read_text())
    if sel["fold"] != args.fold or sel["split_sha256"] != SPLIT_HASH:
        raise ValueError("Main selection does not match this fold")
    lr = sel["learning_rate"]
    summary = dict(model="cgcnn", fold=args.fold, split_sha256=SPLIT_HASH, learning_rate=lr,
                   ablation=f"constant edge length {CONSTANT_ANGSTROM} A on every real edge",
                   learning_rate_source=str(args.main_run / "cgcnn-selection.json"))
    args.output.mkdir(parents=True, exist_ok=True)
    tnp.atomic_write(args.output / "cgcnn-selection.json",
                     lambda f: f.write(json.dumps(summary, indent=2).encode()))
    for seed in args.seed or SEEDS:
        print(f"cgcnn constant-distance | learning rate {lr:g} | seed {seed}", flush=True)
        tnp.run(args.data, args.output / f"lr-{lr:g}" / f"seed-{seed}", "cgcnn", args.device,
                epochs=80, batch_size=64, save_every=100, learning_rate=lr, seed=seed, patience=10)


if __name__ == "__main__":
    main()
