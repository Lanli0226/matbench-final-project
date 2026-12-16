"""Write freeze.json from the capacity pilot receipts. Run once, before any outer-fold job."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(dataset, pilot, out, hardware):
    env = json.loads((pilot / "environment.json").read_text(encoding="utf-8"))
    freeze_lines = (pilot.parent / "pip-freeze.txt").read_text(encoding="utf-8").splitlines()
    pins = dict(line.split("==", 1) for line in freeze_lines if "==" in line)
    capacity = {}
    for task in ("mp_gap", "mp_is_metal"):
        rows = json.loads((pilot / f"{task}.json").read_text(encoding="utf-8"))
        full = [r for r in rows if r["context"] == 84890 and r["query"] == 21223]
        if len(full) != 1 or full[0]["status"] != "ok" or any(r["status"] != "ok" for r in rows):
            raise ValueError(f"No successful full-context pilot for {task}")
        if not any("inner_check" in r and r["status"] == "ok" for r in rows):
            raise ValueError(f"No passing inner sanity gate for {task}")
        capacity[task] = rows
    if json.loads((pilot / "exit.json").read_text(encoding="utf-8"))["exit_codes"] != [0, 0]:
        raise ValueError("Pilot workers did not both succeed")
    setting = dict(precision=capacity["mp_gap"][-1]["precision"], fit_mode=capacity["mp_gap"][-1]["fit_mode"],
                   n_estimators=capacity["mp_gap"][-1]["estimators"])
    if any(r["precision"] != setting["precision"] or r["fit_mode"] != setting["fit_mode"]
           or r["estimators"] != setting["n_estimators"] for rows in capacity.values() for r in rows):
        raise ValueError("Pilot mixed settings")
    freeze = dict(
        issue=19, model_seed=5910, weight_sha256=env["checkpoint_sha256"],
        dataset_manifest_sha256=sha(dataset / "manifest.json"),
        kaggle_dataset="lanli0226/matbench-issue19-mp-input",
        runner_sha256=sha(ROOT / "train.py"), estimator_module_sha256=sha(ROOT / "pilot.py"),
        verifier_sha256=sha(ROOT / "verify.py"),
        torch_cuda={"torch": env["torch"], "cuda": env["cuda"]},
        packages={name: pins[name] for name in ("tabpfn", "numpy", "scikit-learn", "safetensors")},
        hardware=hardware,
        settings={task: dict(setting) for task in ("mp_gap", "mp_is_metal")},
        estimator_fixed=dict(memory_saving_mode=True, enable_torch_compile=False, n_preprocessing_jobs=1,
                             SUBSAMPLE_SAMPLES=None, context="full outer train, no subsampling",
                             regression_point="predict(output_type='mean')",
                             classification_score="predict_proba[:, 1], positive class = metal (1)"),
        scoring=dict(gap="MAE primary on clip(prediction, 0); RMSE secondary; raw prediction saved",
                     metal="ROC-AUC primary; BA at p > 0.5 (tie 0.5 -> nonmetal) and Brier secondary",
                     aggregation="five official folds equal weight, fold SD ddof=1; paired S146-C132 per fold; "
                                 "element-set cluster bootstrap seed 20261211, 4000 draws",
                     gap_bins="zero, (0,0.5], (0.5,3], >3 eV"),
        budget=dict(jobs=20, retries="a failed job may be re-dispatched unchanged; no setting changes after any "
                    "outer score is seen; all 20 jobs scored together once"),
        status="exploratory: official folds were used in earlier project experiments; not a blind test",
        pilot_capacity=capacity,
    )
    out.write_bytes((json.dumps(freeze, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    print(sha(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True, help="directory with environment.json and task receipts")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--hardware", required=True)
    a = cli.parse_args()
    main(a.dataset, a.pilot, a.out, a.hardware)
