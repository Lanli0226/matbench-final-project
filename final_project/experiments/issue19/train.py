"""Produce frozen official-fold predictions. Scoring is a separate operation."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pilot import MODEL_SHA, SEED, estimator, model_path, predict, sha256, write_json

TASKS = ("mp_gap", "mp_is_metal")
VIEWS = {"C132": 132, "S146": 146}
RUNNER = Path(__file__).resolve()


def check_inputs(data, freeze):
    manifest = data / "manifest.json"
    if sha256(manifest) != freeze["dataset_manifest_sha256"]:
        raise ValueError("Unexpected dataset manifest")
    for name, digest in json.loads(manifest.read_text(encoding="utf-8"))["files"].items():
        if sha256(data / name) != digest:
            raise ValueError(f"Input SHA256 mismatch: {name}")
    if freeze["weight_sha256"] != MODEL_SHA or freeze["model_seed"] != SEED:
        raise ValueError("Checkpoint or model seed changed")
    if freeze["runner_sha256"] != sha256(RUNNER):
        raise ValueError("Runner differs from the frozen implementation")
    if freeze["estimator_module_sha256"] != sha256(RUNNER.with_name("pilot.py")):
        raise ValueError("Estimator settings module differs from the frozen implementation")


def fold_dir(root, task, view, fold):
    return root / task / view / f"fold_{fold}"


def checked_existing(folder, settings):
    record = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    if record["settings"] != settings or sha256(folder / "predictions.csv.gz") != record["pred_sha256"]:
        raise ValueError(f"Cannot resume inconsistent predictions at {folder}")
    return record


def worker(task, dataset, run, frozen_path, folds, views):
    import torch

    freeze = json.loads(frozen_path.read_text(encoding="utf-8"))
    check_inputs(dataset, freeze)
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Each worker must have one dedicated T4")
    if {"torch": torch.__version__, "cuda": torch.version.cuda} != freeze["torch_cuda"]:
        raise ValueError("GPU environment differs from the pilot")
    from importlib.metadata import version
    if any(version(name) != wanted for name, wanted in freeze["packages"].items()):
        raise ValueError("Python packages differ from the pilot")
    config = freeze["settings"][task]
    weights = model_path()
    with np.load(dataset / "features.npz", allow_pickle=False) as bundle:
        X = bundle["X"]
    with np.load(dataset / "targets.npz", allow_pickle=False) as bundle:
        y = bundle[task]
    with np.load(dataset / "folds.npz", allow_pickle=False) as data:
        splits = {f: (data[f"{task}_{f}_train"], data[f"{task}_{f}_test"]) for f in folds}
    events = run / f"{task}.jsonl"
    for view in views:
        width = VIEWS[view]
        for fold in folds:
            original, test = splits[fold]
            train = original
            if n := config.get("context_cap"):
                rng = np.random.default_rng(config["sampling_seed"] + fold)
                train = np.sort(rng.choice(train, size=n, replace=False))
            settings = dict(task=task, view=view, width=width, seed=SEED, fold=fold,
                            context=len(train), train_rows=len(original), test_rows=len(test),
                            train_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                            freeze_sha256=sha256(frozen_path), config=config)
            folder = fold_dir(run, task, view, fold)
            if folder.exists():
                checked_existing(folder, settings)
                continue
            with events.open("a", encoding="utf-8") as log:
                print(json.dumps(dict(event="started", **settings)), file=log, flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                try:
                    model = estimator(task, weights, config["precision"], config["fit_mode"])
                    model.fit(X[train, :width], y[train])
                    if model.inference_config_.SUBSAMPLE_SAMPLES is not None:
                        raise ValueError("Unexpected internal context subsampling")
                    torch.cuda.synchronize()
                    fitted = time.perf_counter()
                    pred = predict(model, task, X[test, :width])
                    torch.cuda.synchronize()
                    ended = time.perf_counter()
                    staged = folder.with_name(f".{folder.name}-{os.getpid()}")
                    staged.mkdir(parents=True)
                    file = staged / "predictions.csv.gz"
                    prefix = "mb-" + task.replace("_", "-") + "-"
                    with gzip.open(file, "wt", encoding="utf-8", newline="") as out:
                        writer = csv.writer(out)
                        writer.writerow(("id", "row", "target", "prediction_raw"))
                        writer.writerows((f"{prefix}{int(row)+1:06d}", row, float(truth), value)
                                         for row, truth, value in zip(test, y[test], pred, strict=True))
                    write_json(staged / "receipt.json", dict(
                        settings=settings, fit_s=fitted-start, predict_s=ended-fitted,
                        peak_vram=torch.cuda.max_memory_allocated(),
                        peak_reserved=torch.cuda.max_memory_reserved(),
                        peak_ram_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        gpu=torch.cuda.get_device_name(), pred_sha256=sha256(file),
                    ))
                    staged.rename(folder)
                    del model
                except Exception as error:
                    print(json.dumps(dict(event="failed", error_type=type(error).__name__, **settings)),
                          file=log, flush=True)
                    raise
                print(json.dumps(dict(event="done", **settings)), file=log, flush=True)
                print(f"Saved {task} {view} fold {fold}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", choices=TASKS)
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--views", choices=VIEWS, nargs="+", default=list(VIEWS))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds) or len(set(args.views)) != len(args.views):
        parser.error("Duplicate jobs")
    if args.worker:
        return worker(args.worker, args.dataset, args.out, args.freeze, args.folds, args.views)
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    check_inputs(args.dataset, freeze)
    import shutil
    import torch
    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Kaggle did not provision two T4 devices")
    if args.resume:
        from verify import audit_artifacts
        audit_artifacts(args.dataset, args.freeze, [args.resume], complete=False)
        shutil.copytree(args.resume, args.out, dirs_exist_ok=False)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    if not os.environ.get("TABPFN_TOKEN"):
        from kaggle_secrets import UserSecretsClient
        try:
            os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
        except Exception:
            raise RuntimeError("Attach the TABPFN_TOKEN secret") from None
    try:
        model_path()
    finally:
        os.environ.pop("TABPFN_TOKEN", None)
    base = [sys.executable, str(RUNNER), "--dataset", str(args.dataset), "--freeze", str(args.freeze),
            "--out", str(args.out), "--folds", *map(str, args.folds), "--views", *args.views]
    children = []
    for i, task in enumerate(TASKS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
        children.append(subprocess.Popen(base + ["--worker", task], env=env))
    if [child.wait() for child in children] != [0, 0]:
        raise SystemExit("Incomplete outer-fold batch; retain receipts for resume")


if __name__ == "__main__":
    main()
