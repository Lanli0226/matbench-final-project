"""Regenerate experiment pages and CSV summaries from the curated catalog."""
import argparse
import csv
import io
from collections import defaultdict

from catalog import ROOT, TASKS, experiments


def write(path, content, check):
    target = ROOT / path
    if check:
        if target.read_text(encoding="utf-8") != content:
            raise ValueError(f"Stale file: {path}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")


def generate(check=False):
    records = experiments()
    tables = {
        "experiments": [["task", "id", "model", "source", "entry", "data", "method", "result", "evidence"]],
        "runtime": [["task", "id", "model", "hardware_time_scope"]],
        "leaderboard": [["task", "id", "model", "metric", "mean", "sd", "sd_scope"]],
        "ablation": [["task", "id", "model", "comparison"]],
    }
    tasks = defaultdict(list)
    for r in records:
        task, name, model = r["task"], r["id"], r["model"]
        source = {"trent": "trent 5437bad2", "issue19": "1126 a6f001c2 · #19"}.get(r["source"], "1126 a6f001c2")
        if task == "cross_task":
            source += " · trent 已撤下，保留歷史紀錄"
        tables["experiments"].append([task, name, model, source, r["entry"], r["data"],
                                      r["method"], r["result"], " | ".join(r["evidence"])])
        tables["runtime"].append([task, name, model, r["runtime"]])
        if r["ablation"] != "N/A":
            tables["ablation"].append([task, name, model, r["ablation"]])
        for label, metric, mean, sd in r["scores"]:
            scope = r.get("sd_scope", "seed") if sd is not None else ""
            tables["leaderboard"].append([task, name, label, metric, mean, sd, scope])
        tasks[task].append(f"- [{name} · {r['title']}]({name}/README.md)\n\n  {r['result']}")
        links = "\n".join(f"- [{path}](../../../{path})" for path in r["evidence"])
        run = f"uv run --frozen python scripts/run_experiment.py --task {task} --experiment {name}"
        usage = f"\n\n~~~bash\n{run} -- --help\n~~~" if r["args"] else ""
        write(f"experiments/{task}/{name}/README.md", f"""# {r['title']}

[{TASKS[task]}](../README.md) · {source} · [{model}](../../../{r['entry']})

## 資料與設計

{r['data']}

{r['method']}

## 結果與限制

{r['result']}

## 消融與對照

{r['ablation']}

## 硬體與計時

{r['runtime']}

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../{r['entry']}) · [實驗設定與出處](../../catalog/{r['source']}.json)
{usage}

## 原始紀錄

{links}
""", check)
    for task, items in tasks.items():
        write(f"experiments/{task}/README.md",
              f"# {TASKS[task]}\n\n[回到總覽](../../README.md)\n\n" + "\n\n".join(items) + "\n", check)
    for name, rows in tables.items():
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(rows)
        write(f"results/{name}.csv", stream.getvalue(), check)
    print(len(records), "experiments,", len(tables["leaderboard"])-1, "scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    generate(parser.parse_args().check)
