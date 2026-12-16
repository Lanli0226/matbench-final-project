"""Complete MP-metal's missing C132 and S146 baselines with trent defaults."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from train_property import main as train_property


def run(dataset, output):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    with np.load(dataset / "features.npz", allow_pickle=False) as data:
        X = data["X"]
        names = data["feature_names"]
    np.testing.assert_array_equal(names, manifest["feature_names"])
    with np.load(dataset / "targets.npz", allow_pickle=False) as data:
        y = data["mp_is_metal"]
    ids = np.array([f"mb-mp-is-metal-{i+1:06d}" for i in range(len(y))])
    output.mkdir(parents=True, exist_ok=True)
    for name, width in (("C132", 132), ("S146", 146)):
        target = output / name
        if (target / "summary.json").is_file():
            continue
        archive = output / f"{name}.npz"
        np.savez_compressed(archive, features=X[:, :width], feature_names=names[:width], ids=ids, targets=y)
        train_property("mp_is_metal", archive, target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.dataset, args.out)
