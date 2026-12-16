"""Prepare inner folds for the three remaining neural tasks.

mp tasks: matbench_mp_gap (same inner split as prepare_neural_pilot) and matbench_mp_is_metal reuse the periodic graphs in the MP gap test file. The two MP
datasets hold identical structures row by row, and is_metal equals (gap == 0) on every row
(reports/mp-preparation.json). Only the official is_metal splits and the labels change.

expt: matbench_expt_gap and matbench_expt_is_metal give formulas only. Each material is stored as
its element tokens with atomic fractions (key "amount"), which the composition Transformer reads.

Each fold file holds that fold's official training IDs with a fixed 10% inner validation set
(seed 5910; stratified by label for classification). One test file per task holds every
official test ID tagged by fold.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_neural_pilot import SPLIT_HASH

SPLIT = Path(__file__).resolve().parents[1] / "matbench/matbench_v0.1_validation.json"
EXPT_SHA = {
    "matbench_expt_gap": "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2",
    "matbench_expt_is_metal": "8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887",
}
CLASSIFICATION = {"matbench_mp_is_metal", "matbench_expt_is_metal"}


def official_splits(task):
    raw = SPLIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_HASH:
        raise ValueError("Unexpected Matbench split file")
    folds = json.loads(raw)["splits"][task]
    return {k: ([int(s.rsplit("-", 1)[1]) for s in folds[f"fold_{k}"]["train"]],
                [int(s.rsplit("-", 1)[1]) for s in folds[f"fold_{k}"]["test"]]) for k in range(5)}


def inner_validation(pool, labels, classification):
    """Fixed 10% validation; per class for classification, as in the round-3 plan."""
    pool = np.array(sorted(pool))
    if not classification:
        order = np.random.default_rng(5910).permutation(pool)
        return set(order[:(len(pool) + 9) // 10].tolist())
    chosen = set()
    for value in (0.0, 1.0):
        members = pool[labels[pool] == value]
        order = np.random.default_rng(5910).permutation(members)
        chosen |= set(order[:(len(members) + 9) // 10].tolist())
    return chosen


def subset(source, ids, extra):
    """Rows of a segment-packed file (z/offsets plus per-site arrays), in the given ID order."""
    where = {int(i): r for r, i in enumerate(source["ids"])}
    rows = [where[i] for i in ids]
    off = source["offsets"]
    seg = [np.arange(off[r], off[r + 1]) for r in rows]
    sites = np.concatenate(seg)
    out = dict(ids=np.asarray(ids), z=source["z"][sites],
               offsets=np.concatenate([[0], np.cumsum([len(s) for s in seg])]))
    for key in ("neighbors", "dist", "amount"):
        if key in source:
            out[key] = source[key][sites]
    out.update(extra)
    return out


def write(path, arrays):
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    np.savez_compressed(path, **arrays)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(task, source, labels, out_dir):
    """labels: array indexed by material number (1-based)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    classification = task in CLASSIFICATION
    splits = official_splits(task)
    report = dict(task=task, split_sha256=SPLIT_HASH, classification=classification, folds={})
    fold_of = {}
    for k, (train, test) in splits.items():
        if set(train) & set(test):
            raise ValueError(f"Train/test overlap in fold {k}")
        val = inner_validation(train, labels, classification)
        ids = sorted(train)
        arrays = subset(source, ids, dict(is_val=np.isin(ids, sorted(val)),
                                          y=labels[ids].astype(np.float32)))
        digest = write(out_dir / f"fold{k}.npz", arrays)
        y = labels[ids]
        report["folds"][k] = dict(train=len(ids) - len(val), validation=len(val), test=len(test),
                                  sha256=digest,
                                  positive_fraction_train=float(y[~arrays["is_val"]].mean()) if classification else None,
                                  positive_fraction_validation=float(y[arrays["is_val"]].mean()) if classification else None)
        fold_of.update({i: k for i in test})
    ids = sorted(fold_of)
    if len(ids) != len(source["ids"]):
        raise ValueError("Test folds do not cover every material once")
    arrays = subset(source, ids, dict(fold=np.array([fold_of[i] for i in ids], np.int8),
                                      is_val=np.zeros(len(ids), bool), y=labels[ids].astype(np.float32)))
    report["test_sha256"] = write(out_dir / "test_all.npz", arrays)
    report["samples"] = len(ids)
    if classification:
        report["positive_fraction"] = float(labels[ids].mean())
    (out_dir / "preparation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def mp_task(task, gap_test, out_dir):
    """Both MP tasks from the MP gap test file (graphs for every material, gap labels)."""
    with np.load(gap_test, allow_pickle=False) as d:
        source = {k: d[k] for k in d.files}
    labels = np.full(int(source["ids"].max()) + 1, np.nan)
    gap = source["y"].astype(float)
    labels[source["ids"]] = (gap == 0).astype(float) if task == "matbench_mp_is_metal" else gap
    emit(task, source, labels, out_dir)


def expt(task, raw, out_dir):
    from pymatgen.core import Composition

    content = Path(raw).read_bytes()
    if hashlib.sha256(content).hexdigest() != EXPT_SHA[task]:
        raise ValueError(f"Unexpected dataset version: {raw}")
    table = json.loads(gzip.decompress(content))
    assert table["index"] == list(range(len(table["data"])))
    z, amount, offsets, labels = [], [], [0], [np.nan]
    for formula, value in table["data"]:
        comp = Composition(formula, strict=True).fractional_composition
        items = sorted((el.Z, frac) for el, frac in comp.items())
        z.extend(a for a, _ in items)
        amount.extend(b for _, b in items)
        offsets.append(len(z))
        labels.append(float(value))
    source = dict(ids=np.arange(1, len(table["data"]) + 1), z=np.array(z, np.uint8),
                  amount=np.array(amount, np.float32), offsets=np.array(offsets))
    emit(task, source, np.array(labels), out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["matbench_mp_gap", "matbench_mp_is_metal", *EXPT_SHA])
    parser.add_argument("source", type=Path, help="MP gap test_all.npz, or the expt .json.gz")
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    if args.task.startswith("matbench_mp_"):
        mp_task(args.task, args.source, args.out_dir)
    else:
        expt(args.task, args.source, args.out_dir)


if __name__ == "__main__":
    main()
