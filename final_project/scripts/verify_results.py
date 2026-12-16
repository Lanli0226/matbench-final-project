"""Check evidence and independently score archived predictions without fitting models."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from statistics import mean, stdev

from sklearn.metrics import roc_auc_score

from catalog import ROOT
from generate_report import generate


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def score(task, truth, predictions):
    if task.endswith("_gap"):
        return mean(abs(x-y) for x, y in zip(truth, predictions, strict=True))
    return float(roc_auc_score(truth, predictions))


def verify_trent(splits):
    rows = []
    for path in sorted((ROOT / "runs/neural-predictions").glob("*.csv.gz")):
        task = "matbench_" + path.name.split("-")[0]
        groups = {}
        with gzip.open(path, "rt", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                fold = int(r["fold"])
                values = [float(r[f"seed_{n}"]) for n in (5910, 5911, 5912)]
                require(math.isclose(mean(values), float(r["ensemble"]), abs_tol=1e-5), path)
                groups.setdefault(fold, []).append((r["material_id"], float(r["y_true"]), values))
        expected = {0} if "fold0-" in path.name else {2} if "fold2-" in path.name else set(range(5))
        require(set(groups) == expected, path)
        for fold, items in sorted(groups.items()):
            ids, y, values = zip(*items)
            require(sorted(ids) == sorted(splits[task][f"fold_{fold}"]["test"]), (path, fold))
            for seed, pred in enumerate(zip(*values), 5910):
                rows.append([path.name, task, fold, seed, score(task, y, pred)])
    require(len(rows) == 192, "Expected 12 five-fold and 4 single-fold trent files")
    return rows


def verify_tabpfn(splits):
    summaries = json.loads(read("runs/issue19/seeds.json"))
    rows = []
    for task in ("mp_gap", "mp_is_metal"):
        for view in ("C132", "S146"):
            scores = []
            for seed, folder in enumerate(("official-v4", "seed-5911", "seed-5912"), 5910):
                by_fold = []
                for fold in range(5):
                    path = ROOT / f"runs/issue19/{folder}/run/{task}/{view}/fold_{fold}"
                    receipt = json.loads((path / "receipt.json").read_bytes())
                    data = path / "predictions.csv.gz"
                    require(hashlib.sha256(data.read_bytes()).hexdigest() == receipt["pred_sha256"], data)
                    with gzip.open(data, "rt", encoding="utf-8") as fh:
                        samples = list(csv.DictReader(fh))
                    expected = splits["matbench_" + task][f"fold_{fold}"]["test"]
                    require(sorted(r["id"] for r in samples) == sorted(expected), path)
                    y = [float(r["target"]) for r in samples]
                    pred = [float(r["prediction_raw"]) for r in samples]
                    if task == "mp_gap":
                        pred = [max(0., x) for x in pred]
                    by_fold.append(score(task, y, pred))
                    rows.append([task, view, fold, seed, by_fold[-1], receipt["fit_s"],
                                 receipt["predict_s"], receipt["gpu"], receipt["peak_vram"]])
                scores.append(mean(by_fold))
            summary = summaries[task][view]
            for value, key in [(mean(scores), "mean"), (stdev(scores), "seed_sd")]:
                require(math.isclose(value, summary[key], abs_tol=1e-8), (task, view, key))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save recalculated fold metrics")
    args = parser.parse_args()
    generate(check=True)
    for name, digest in json.loads(read("data/trent.json")).items():
        raw = (ROOT / name).read_bytes()
        if name.endswith((".py", ".md", ".json")):
            raw = raw.replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, name)
    splits = json.loads(read("../matbench/matbench_v0.1_validation.json"))["splits"]
    for name, header, rows in [
        ("trent_folds", "file task fold seed score", verify_trent(splits)),
        ("issue19_folds", "task view fold seed score fit_s predict_s gpu peak_vram_bytes", verify_tabpfn(splits)),
    ]:
        path = ROOT / f"results/{name}.csv"
        if args.write:
            with path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh, lineterminator="\n").writerows([header.split(), *rows])
        else:
            with path.open(encoding="utf-8") as fh:
                reference = list(csv.reader(fh))
            require(reference[0] == header.split(), name)
            for actual, expected in zip(rows, reference[1:], strict=True):
                for value, target in zip(actual, expected, strict=True):
                    require(math.isclose(value, float(target), abs_tol=1e-9)
                            if isinstance(value, float) else str(value) == target, (name, actual))
        print(name, len(rows), "fold/seed scores")


if __name__ == "__main__":
    main()
