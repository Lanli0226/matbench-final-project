"""Bundle research code and original run files. Run from the Git checkout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from catalog import ROOT
from generate_report import generate

REPO = ROOT.parent
BASE = "a6f001c21ef9067f698d6feb1b259bdde564f2e7"
TRENT = "5437bad22a869a29d0c8f18e14725787c5889112"


def tracked(ref):
    listing = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", ref, "final_project"],
                                      cwd=REPO)
    return set(listing.decode().rstrip("\0").split("\0"))


def files():
    original = tracked(BASE)
    imported = set("final_project/" + p for p in json.loads((ROOT / "data/trent.json").read_bytes()))
    omitted = {name for name in tracked(TRENT) if "/runs/" in name} - original - imported
    if omitted:
        raise ValueError(f"Missing trent runs: {omitted}")
    for name in sorted(original | imported):
        path = Path(name)
        if path.parts[1].startswith(("handoff", "slides")) or path.suffix.lower() in {".pptx", ".ppt"}:
            continue
        if path.parts[1] == "output" and path.parts[2] != "figures":
            continue
        # The original commits used a different folder for the fold 0 checkpoints.
        target = name.replace("runs/neural-handoff/", "runs/neural-checkpoints/")
        yield target, "1126" if name in original else "trent"
    for pattern in ("pyproject.toml", "uv.lock", ".python-version", "data/*.json", "data/README.md",
                    "docs/*.md", "scripts/*.py", "src/**/*.py", "src/**/*.md", "tests/*.py",
                    "environments/*.md", "notebooks/*.md", "experiments/catalog/*.json",
                    "experiments/matbench_*/**/README.md", "experiments/cross_task/**/README.md",
                    "results/*.csv"):
        for path in sorted(ROOT.glob(pattern)):
            if path.name != "run_files.csv":
                yield path.relative_to(REPO).as_posix(), "project"
    for path in ("LICENSE", "matbench/matbench_v0.1_validation.json", "matbench/matbench_v0.1_dataset_metadata.json"):
        yield path, "1126"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, help="directory containing the four official .json.gz files")
    args = parser.parse_args()
    generate(check=True)
    selected = dict(files())
    runs = []
    for name, source in selected.items():
        if "/runs/" in name:
            path = REPO / name
            runs.append([source, name.removeprefix("final_project/"), path.stat().st_size,
                         hashlib.sha256(path.read_bytes()).hexdigest()])
    manifest = ROOT / "results/run_files.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([["source", "path", "bytes", "sha256"], *runs])
    print(len(runs), "run files", flush=True)
    selected["final_project/results/run_files.csv"] = "project"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as package:
        for name in sorted(selected):
            path = REPO / name
            if not path.resolve().is_relative_to(REPO):
                raise ValueError(path)
            package.write(path, name)
        if args.data:
            for name, digest in json.loads((ROOT / "data/manifest.json").read_bytes()).items():
                path = args.data / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(path)
                package.write(path, "final_project/data/raw/" + name, compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(args.output) as package:
        bad = package.testzip()
        if bad:
            raise ValueError(bad)
        for _, name, size, digest in runs:
            data = package.read("final_project/" + name)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name)
        print(len(package.namelist()), "files checked", args.output)


if __name__ == "__main__":
    main()
