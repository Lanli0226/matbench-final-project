"""Emit Colab cells (single T4) for the issue 19 pilot or frozen training. Tasks run one after another."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SETUP = """import os, subprocess, sys, json, platform
from pathlib import Path
from google.colab import userdata
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1", MPLBACKEND="Agg")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "tabpfn==10.2.0"], check=True)
Path("/content/issue19").mkdir(exist_ok=True)
with open("/content/issue19/pip-freeze.txt", "w", encoding="utf-8") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, stdout=f)
os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
print("setup ok")
"""

UPLOAD = """from google.colab import files
data = Path("/content/issue19/input"); data.mkdir(parents=True, exist_ok=True)
for name, blob in files.upload().items():
    (data / name).write_bytes(blob)
print(sorted(p.name for p in data.iterdir()))
"""


def cells(mode, freeze=None, folds=range(5), views=("C132", "S146")):
    files = {name: (ROOT / name).read_bytes() for name in ("pilot.py", "train.py", "verify.py")}
    if freeze:
        files["freeze.json"] = freeze.read_bytes()
    write = (f"code = Path('/content/issue19/code'); code.mkdir(exist_ok=True)\n"
             f"for name, blob in {files!r}.items():\n    (code / name).write_bytes(blob)\n")
    if mode == "pilot":
        run = write + """import torch
out = Path("/content/issue19/pilot"); out.mkdir(exist_ok=True)
from importlib.metadata import version
(out / "environment.json").write_text(json.dumps({
    "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "tabpfn": version("tabpfn"),
    "numpy": version("numpy"), "sklearn": version("scikit-learn"),
    "checkpoint_sha256": "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3", "seed": 5910,
    "probe": False, "gpus": [{"name": torch.cuda.get_device_name(0),
                              "vram_bytes": torch.cuda.get_device_properties(0).total_memory}],
    "ram_total_kib": int(Path("/proc/meminfo").read_text().split()[1])}, indent=2), encoding="utf-8")
codes = []
for task in ("mp_gap", "mp_is_metal"):
    codes.append(subprocess.run([sys.executable, str(code / "pilot.py"), "--worker", task, "--dataset", str(data),
                                 "--out", str(out / f"{task}.json")]).returncode)
(out / "exit.json").write_text(json.dumps({"exit_codes": codes}), encoding="utf-8")
subprocess.run(["cp", "/content/issue19/pip-freeze.txt", "/content/issue19/pilot-freeze.txt"])
print("PILOT_EXIT", codes)
"""
    else:
        args = ["--folds", *map(str, folds), "--views", *views]
        run = write + f"""codes = []
for task in ("mp_gap", "mp_is_metal"):
    codes.append(subprocess.run([sys.executable, str(code / "train.py"), "--worker", task, "--dataset", str(data),
                                 "--freeze", str(code / "freeze.json"), "--out", "/content/issue19/run"]
                                + {args!r}).returncode)
print("TRAIN_EXIT", codes)
"""
    for text in (SETUP, UPLOAD, run):
        compile(text, "<cell>", "exec")
    return [SETUP, UPLOAD, run]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pilot", "train"))
    cli.add_argument("out", type=Path)
    cli.add_argument("--freeze", type=Path)
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(cells(a.mode, a.freeze), 1):
        (a.out / f"cell{i}.py").write_bytes(text.encode("utf-8"))
    print(a.out)
