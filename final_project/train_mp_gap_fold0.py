"""Select a learning rate on an MP gap inner split and repeat it."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from prepare_neural_pilot import SPLIT_HASH
from train_neural_pilot import atomic_write, run


def check_split(path, fold_index=0):
    split_path = Path(__file__).resolve().parents[1] / "matbench/matbench_v0.1_validation.json"
    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != SPLIT_HASH:
        raise ValueError("Unexpected Matbench split file")
    fold = json.loads(split_bytes)["splits"]["matbench_mp_gap"][f"fold_{fold_index}"]
    pool = sorted(int(material.rsplit("-", 1)[1]) for material in fold["train"])
    order = np.random.default_rng(5910).permutation(pool)
    expected_validation = set(order[:(len(pool) + 9) // 10])
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"]
        validation = data["is_val"]
        if (len(ids) != len(pool) or set(ids) != set(pool)
                or set(ids[validation]) != expected_validation):
            raise ValueError(f"Expected the complete MP gap fold {fold_index} inner split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=["transformer", "cgcnn"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    check_split(args.data, args.fold)
    torch.set_num_threads(2)

    def fit(rate, seed):
        target = args.output / f"lr-{rate:g}" / f"seed-{seed}"
        print(f"{args.model} | learning rate {rate:g} | seed {seed}", flush=True)
        return run(args.data, target, args.model, args.device, epochs=80, batch_size=64,
                   save_every=100, learning_rate=rate, seed=seed, patience=10)

    candidates = {rate: fit(rate, 5910) for rate in (0.001, 0.0003)}
    selected = min(candidates, key=lambda rate: (candidates[rate]["best_validation_mae_eV"], rate))
    selected_path = args.output / f"{args.model}-selection.json"
    selection = dict(model=args.model, fold=args.fold, split_sha256=SPLIT_HASH,
                     learning_rate=selected, candidates=candidates)
    atomic_write(selected_path, lambda f: f.write(json.dumps(selection, indent=2).encode()))
    repeats = {seed: fit(selected, seed) for seed in (5911, 5912)}
    selection["repeats"] = repeats
    atomic_write(selected_path, lambda f: f.write(json.dumps(selection, indent=2).encode()))


if __name__ == "__main__":
    main()
