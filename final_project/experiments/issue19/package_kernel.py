"""Package only explicitly listed code into a private Kaggle notebook."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def code(source):
    compile(source, "<notebook>", "exec")
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=source.splitlines(True))


def package(output, owner, dataset=None, inventory=False):
    output.mkdir(parents=True, exist_ok=True)
    title = "Matbench issue19 T4 runtime check" if inventory else "Matbench issue19 T4 pilot"
    slug = title.lower().replace(" ", "-")
    setup = """import os, subprocess, sys
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1", MPLBACKEND="Agg")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "tabpfn==10.2.0"], check=True)
with open("/kaggle/working/pip-freeze.txt", "w", encoding="utf-8") as freeze:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, stdout=freeze)
"""
    payload = (ROOT / "pilot.py").read_text(encoding="utf-8")
    script = "/kaggle/working/issue19_pilot.py"
    args = [] if dataset else ["--probe"]
    if inventory:
        args.append("--inventory")
    # Kaggle's mount layout varies; locate the single attached manifest at runtime.
    locate = ("found = sorted(Path('/kaggle/input').rglob('manifest.json'))\n"
              "assert len(found) == 1, found\n"
              "print('dataset', found[0].parent, flush=True)\n"
              "args = args + ['--dataset', str(found[0].parent)]\n") if dataset else ""
    launcher = (f"from pathlib import Path\n"
                f"Path({script!r}).write_text({payload!r}, encoding='utf-8')\n"
                f"args = {args!r}\n{locate}"
                f"subprocess.run([sys.executable, {script!r}] + args, check=True)\n")
    notebook = dict(cells=[code(setup), code(launcher)], metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
    name = "pilot.ipynb"
    metadata = dict(id=f"{owner}/{slug}", title=title, code_file=name, language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
                    machine_shape="NvidiaTeslaT4", dataset_sources=[dataset] if dataset else [])
    for filename, value in ((name, notebook), ("kernel-metadata.json", metadata)):
        (output / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def package_train(output, owner, dataset, freeze, batch, folds, views, resume=None):
    """Frozen outer-fold batch. Modules and freeze are embedded byte-for-byte."""
    output.mkdir(parents=True, exist_ok=True)
    title = f"Matbench issue19 train {batch}"
    slug = title.lower().replace(" ", "-")
    files = {name: (ROOT / name).read_bytes() for name in ("pilot.py", "train.py", "verify.py")}
    files["freeze.json"] = freeze.read_bytes()
    setup = """import os, subprocess, sys
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1", MPLBACKEND="Agg")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "tabpfn==10.2.0"], check=True)
with open("/kaggle/working/pip-freeze.txt", "w", encoding="utf-8") as freeze:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, stdout=freeze)
"""
    args = ["--folds", *map(str, folds), "--views", *views]
    locate = ("from pathlib import Path\n"
              "code = Path('/kaggle/working/issue19'); code.mkdir(exist_ok=True)\n"
              f"for name, data in {files!r}.items():\n    (code / name).write_bytes(data)\n"
              "found = sorted(Path('/kaggle/input').rglob('manifest.json'))\n"
              "assert len(found) == 1, found\n"
              f"args = {args!r}\n")
    if resume:
        locate += ("prior = sorted({p.parent for p in Path('/kaggle/input').rglob('*.jsonl') if p.parent.name == 'run'})\n"
                   "assert len(prior) == 1, prior\n"
                   "args += ['--resume', str(prior[0])]\n")
    seed = json.loads(freeze.read_bytes())["model_seed"]
    launcher = locate + (f"os.environ['ISSUE19_MODEL_SEED'] = '{seed}'\n"
                         "subprocess.run([sys.executable, str(code / 'train.py'), '--dataset', str(found[0].parent),\n"
                         "                '--freeze', str(code / 'freeze.json'), '--out', '/kaggle/working/run'] + args,\n"
                         "               check=True)\n")
    notebook = dict(cells=[code(setup), code(launcher)], metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
    metadata = dict(id=f"{owner}/{slug}", title=title, code_file="train.ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
                    machine_shape="NvidiaTeslaT4", dataset_sources=[dataset],
                    kernel_sources=[resume] if resume else [])
    for filename, value in (("train.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (output / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--freeze", type=Path, help="Package a frozen training batch instead of the pilot")
    parser.add_argument("--batch")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--views", nargs="+", default=["C132", "S146"])
    parser.add_argument("--resume", help="owner/kernel whose /kaggle/working/run is resumed")
    args = parser.parse_args()
    if args.freeze:
        package_train(args.output, args.owner, args.dataset, args.freeze, args.batch, args.folds, args.views,
                      args.resume)
    else:
        package(args.output, args.owner, args.dataset, args.inventory)
