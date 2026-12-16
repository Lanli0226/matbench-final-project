"""Look up an experiment, then forward explicit arguments to its original entry point."""
import argparse
from pathlib import Path
import subprocess
import sys

from catalog import ROOT, experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    parser.add_argument("--experiment")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="-- followed by original arguments")
    options = parser.parse_args()
    choices = [e for e in experiments() if options.task in (None, e["task"])]
    if options.list:
        for e in choices:
            print(e["task"], e["id"], e["title"])
        return
    selected = [e for e in choices if e["id"] == options.experiment]
    if not options.task or len(selected) != 1:
        parser.error("Specify --task and --experiment from --list")
    item = selected[0]
    entry = ROOT / item["entry"]
    args = options.args
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        print((ROOT / "experiments" / item["task"] / item["id"] / "README.md").read_text(encoding="utf-8"))
        return
    raise SystemExit(subprocess.call([sys.executable, str(entry), *args], cwd=Path.cwd()))


if __name__ == "__main__":
    main()
