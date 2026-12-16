"""TabPFN v3.5 dual-T4 capacity pilot. Never scores an official test set."""

import argparse
import gc
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

# Amendment 02: extra model seeds 5911/5912 are injected by the launcher; default stays 5910.
SEED = int(os.environ.get("ISSUE19_MODEL_SEED", "5910"))
SIZE = 84890
QUERY = 21223
VERSION = "10.2.0"
MODEL = "tabpfn-v3.5-20260909.safetensors"
MODEL_SHA = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
ESTIMATORS = 8  # TabPFN 10.2.0 DEFAULT_N_ESTIMATORS; same count as the issue 12 classifier


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(staged, path)


def model_path():
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import download_model, prepend_cache_path

    path = Path(prepend_cache_path(MODEL))
    if not path.exists():
        status = download_model(path, version=ModelVersion.V3_5, which="regressor", model_name=path.name)
        if status != "ok":
            raise RuntimeError("Unable to obtain the licensed TabPFN checkpoint")
    if sha256(path) != MODEL_SHA:
        raise ValueError("Unexpected TabPFN v3.5 checkpoint SHA256")
    return path


def estimator(kind, weights, precision, mode, device="cuda:0"):
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    cls = TabPFNClassifier if kind == "mp_is_metal" else TabPFNRegressor
    return cls.create_default_for_version(
        ModelVersion.V3_5, model_path=weights, device=device, n_estimators=ESTIMATORS,
        random_state=SEED, fit_mode=mode,
        # Amendment 01: forced torch.float16 cast weights and reductions to fp16 and produced constant
        # predictions on MP; "auto" is TabPFN's GPU autocast (fp16 matmuls, fp32 reductions).
        inference_precision=precision if precision == "auto" else getattr(torch, precision),
        memory_saving_mode=True, enable_torch_compile=False, n_preprocessing_jobs=1,
        inference_config={"SUBSAMPLE_SAMPLES": None},
    )


def predict(model, kind, X):
    import numpy as np

    if kind == "mp_is_metal":
        if model.classes_.tolist() != [0, 1]:
            raise ValueError("Positive class must represent metal")
        values = model.predict_proba(X)[:, 1]
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Invalid positive probabilities")
    else:
        values = model.predict(X, output_type="mean")
    if values.shape != (len(X),) or not np.isfinite(values).all():
        raise ValueError("Incorrect prediction count or nonfinite predictions")
    if len(values) > 1 and np.ptp(values) == 0:
        raise ValueError("Degenerate constant predictions")
    return values


def worker(kind, out, dataset, precision, mode, probe=False):
    import numpy as np
    import torch

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one externally assigned T4 in each worker")
    random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    max_rows = 5000 if probe else SIZE
    queries = 512 if probe else QUERY
    counts = (1000, 5000) if probe else (1000, 5000, 10000, 20000, 40000, SIZE)
    if dataset:
        for name, digest in json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["files"].items():
            if sha256(dataset / name) != digest:
                raise ValueError(f"Input SHA256 mismatch: {name}")
        with np.load(dataset / "features.npz", allow_pickle=False) as data:
            features = data["X"]
        with np.load(dataset / "folds.npz", allow_pickle=False) as data:
            train = data[f"{kind}_0_train"]
        if len(train) != SIZE or len(np.unique(train)) != SIZE:
            raise ValueError("Unexpected official outer train IDs")
        chosen = rng.permutation(train)
        X = features[chosen[:max_rows]]
        if (max_rows + queries) <= len(chosen):
            Q = features[chosen[max_rows:max_rows + queries]]
        else:
            # Capacity-only synthetic queries cannot overlap any real official row.
            small = features[chosen[:2048]]
            Q = np.ascontiguousarray(rng.normal(small.mean(axis=0), small.std(axis=0), (queries, 146)),
                                     dtype=np.float32)
    else:
        X = rng.normal(size=(max_rows, 146)).astype(np.float32)
        Q = rng.normal(size=(queries, 146)).astype(np.float32)
    # Synthetic labels throughout; never read official y in the capacity pilot.
    y = (np.arange(len(X)) % 2 if kind == "mp_is_metal" else rng.gamma(2, 1, len(X)))
    weights = model_path()
    rows = []
    for n in counts:
        del_model = None
        q = Q if n == max_rows else Q[:512]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        record = dict(context=n, query=len(q), precision=precision, fit_mode=mode, seed=SEED,
                      estimators=ESTIMATORS, requested_features=X.shape[1], status="started")
        rows.append(record)
        write_json(out, rows)
        try:
            del_model = estimator(kind, weights, precision, mode)
            del_model.fit(X[:n], y[:n])
            torch.cuda.synchronize()
            trained = time.perf_counter()
            if del_model.inference_config_.SUBSAMPLE_SAMPLES is not None:
                raise ValueError("Unexpected internal context subsampling")
            if del_model.n_estimators != ESTIMATORS:
                raise ValueError("Estimator count was not applied as frozen")
            values = predict(del_model, kind, q)
            torch.cuda.synchronize()
            record.update(status="ok", fit_s=trained-start, predict_s=time.perf_counter()-trained,
                          prediction_sha256=hashlib.sha256(values.tobytes()).hexdigest())
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, detail=str(error)[:600])
            raise
        finally:
            record.update(peak_vram_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          peak_ram_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          elapsed_s=time.perf_counter()-start)
            write_json(out, rows)
            print(kind, record, flush=True)
            del del_model
    if dataset:
        # Inner sanity gate on real labels, entirely inside official fold-0 outer train; no outer test row.
        with np.load(dataset / "targets.npz", allow_pickle=False) as data:
            truth = data[kind]
        fit_rows, hold_rows = chosen[:40000], chosen[40000:42048]
        model = estimator(kind, weights, precision, mode)
        model.fit(features[fit_rows], truth[fit_rows])
        values = predict(model, kind, features[hold_rows])
        held = truth[hold_rows]
        if kind == "mp_is_metal":
            from sklearn.metrics import roc_auc_score
            check = dict(metric="inner_auc", value=float(roc_auc_score(held, values)), floor=0.8)
            ok = check["value"] > check["floor"]
        else:
            baseline = float(np.abs(held - truth[fit_rows].mean()).mean())
            check = dict(metric="inner_mae", value=float(np.abs(held - values.clip(0)).mean()),
                         constant_mean_mae=baseline)
            ok = check["value"] < 0.8 * baseline
        rows.append(dict(context=40000, query=len(hold_rows), precision=precision, fit_mode=mode, seed=SEED,
                         estimators=ESTIMATORS, status="ok" if ok else "failed", inner_check=check))
        write_json(out, rows)
        print(kind, rows[-1], flush=True)
        if not ok:
            raise ValueError("Inner sanity gate failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/issue19-pilot"))
    parser.add_argument("--worker", choices=("mp_gap", "mp_is_metal"))
    parser.add_argument("--precision", choices=("auto", "float32", "float16"), default="auto")
    parser.add_argument("--mode", choices=("fit_preprocessors", "fit_with_cache"), default="fit_preprocessors")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    if version("tabpfn") != VERSION:
        raise RuntimeError("TabPFN package differs from the frozen pilot version")
    if args.worker:
        return worker(args.worker, args.out, args.dataset, args.precision, args.mode, args.probe)
    import torch

    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Kaggle did not provision two T4 devices")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "environment.json", {
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "tabpfn": version("tabpfn"), "numpy": version("numpy"), "sklearn": version("scikit-learn"),
        "checkpoint_sha256": MODEL_SHA, "seed": SEED, "probe": args.probe,
        "gpus": [{"name": torch.cuda.get_device_name(i),
                  "vram_bytes": torch.cuda.get_device_properties(i).total_memory} for i in range(2)],
        "ram_total_kib": int(Path("/proc/meminfo").read_text().split()[1]),
    })
    if args.inventory:
        print("Verified two T4 devices and installed TabPFN; no estimator was fitted.", flush=True)
        return
    if not os.environ.get("TABPFN_TOKEN"):
        from kaggle_secrets import UserSecretsClient

        try:
            os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
        except Exception:
            raise RuntimeError("Attach the TABPFN_TOKEN secret to this private Kaggle notebook") from None
    try:
        model_path()
    finally:
        os.environ.pop("TABPFN_TOKEN", None)
    command = [sys.executable, str(Path(__file__).resolve()), "--precision", args.precision, "--mode", args.mode]
    if args.dataset:
        command += ["--dataset", str(args.dataset)]
    if args.probe:
        command += ["--probe"]
    children = []
    for i, kind in enumerate(("mp_gap", "mp_is_metal")):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        cmd = command + ["--worker", kind, "--out", str(args.out / f"{kind}.json")]
        children.append(subprocess.Popen(cmd, env=env))
    exits = [child.wait() for child in children]
    write_json(args.out / "exit.json", dict(exit_codes=exits))
    if exits != [0, 0]:
        raise SystemExit("One or both pilot workers failed; see receipts")


if __name__ == "__main__":
    main()
