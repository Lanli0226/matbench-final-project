"""Prepare the same inner fold for both MP band-gap models."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


RAW_HASH = "58b65746bd88329986ed66031a2ac1369c7c522f7bc9f9081528e07097c2c057"
SPLIT_HASH = "94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d"


def neighbors(lattice, coords):
    from pymatgen.optimization.neighbors import find_points_in_spheres

    cart = np.ascontiguousarray(coords @ lattice)
    src, dst, images, dist = find_points_in_spheres(
        cart, cart, 8.0, np.ones(3, dtype=np.int64), lattice)
    valid = (src != dst) | np.any(images != 0, axis=1)
    src, dst, dist = src[valid], dst[valid], dist[valid]
    order = np.lexsort((dst, np.round(dist, 10), src))
    count = np.bincount(src, minlength=len(cart))
    slot = np.arange(len(src)) - np.repeat(np.cumsum(count) - count, count)
    keep = slot < 12
    idx = np.zeros((len(cart), 12), dtype=np.int32)
    lengths = np.zeros_like(idx, dtype=np.float32)
    pos = (src[order][keep], slot[keep])
    idx[pos], lengths[pos] = dst[order][keep], dist[order][keep]
    if np.any(dist < 1e-7):
        raise ValueError("Distinct periodic sites coincide")
    return idx, lengths, int((count > 12).sum())


def prepare(raw, splitfile, output, limit=2048, fold_index=0):
    import ijson
    from pymatgen.core import Element

    started = perf_counter()
    for path, expected in ((raw, RAW_HASH), (splitfile, SPLIT_HASH)):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected source: {path}")
    fold = json.loads(Path(splitfile).read_bytes())["splits"]["matbench_mp_gap"][f"fold_{fold_index}"]
    pool = np.array(sorted(int(s.rsplit("-", 1)[1]) for s in fold["train"]))
    rng = np.random.default_rng(5910)
    pool = rng.permutation(pool)
    nval = int(np.ceil(len(pool) / 10))
    val, train = pool[:nval], pool[nval:]
    if limit:
        take_val = int(np.ceil(limit / 10))
        val, train = val[:take_val], train[:limit - take_val]
    chosen = set(val) | set(train)
    assert chosen.isdisjoint(int(s.rsplit("-", 1)[1]) for s in fold["test"])
    labels, ids, atoms, bonds, distances, offsets = [], [], [], [], [], [0]
    truncated = 0
    with gzip.open(raw) as stream:
        for i, (structure, y) in enumerate(ijson.items(stream, "data.item", use_float=True), 1):
            if i not in chosen:
                continue
            sites = structure["sites"]
            if any(len(s["species"]) != 1 or s["species"][0]["occu"] != 1 for s in sites):
                raise ValueError(f"Unexpected mixed site in material {i}")
            z = [Element(s["species"][0]["element"]).Z for s in sites]
            idx, length, cut = neighbors(np.asarray(structure["lattice"]["matrix"], dtype=float),
                                         np.asarray([s["abc"] for s in sites]))
            atoms.extend(z)
            bonds.append(idx)
            distances.append(length)
            offsets.append(len(atoms))
            ids.append(i)
            labels.append(y)
            truncated += cut
    if set(ids) != chosen:
        raise ValueError("Incomplete material coverage")
    np.savez_compressed(output, ids=ids, is_val=np.isin(ids, val), z=np.array(atoms, np.uint8),
                        y=np.asarray(labels, np.float32), offsets=offsets,
                        neighbors=np.concatenate(bonds), dist=np.concatenate(distances))
    return dict(train=len(train), validation=len(val), sites=len(atoms), truncated_sites=truncated,
                preparation_seconds=round(perf_counter()-started, 2), fold=fold_index, seed=5910,
                raw_sha256=RAW_HASH, splits_sha256=SPLIT_HASH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    splitfile = Path(__file__).resolve().parents[1] / "matbench/matbench_v0.1_validation.json"
    print(json.dumps(prepare(args.raw, splitfile, args.output, limit=0, fold_index=args.fold),
                     indent=2))
