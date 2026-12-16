"""Read the curated experiment records without importing training dependencies."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "matbench_expt_gap": "實驗能隙",
    "matbench_expt_is_metal": "實驗金屬性",
    "matbench_mp_gap": "MP 能隙",
    "matbench_mp_is_metal": "MP 金屬性",
    "cross_task": "跨任務研究",
}


def experiments():
    records = {}
    for path in sorted((ROOT / "experiments/catalog").glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            task, name = row["task"], row["id"]
            key = (task, name)
            if task not in TASKS or not re.fullmatch(r"[0-9]{2}_[a-z0-9_]+", name) or key in records:
                raise ValueError(f"Invalid or duplicate experiment {key}")
            for item in [row["entry"], *row["evidence"]]:
                target = (ROOT / item).resolve(strict=True)
                if not target.is_relative_to(ROOT) or any(
                    part.startswith(("slides", "handoff")) for part in target.relative_to(ROOT).parts
                ):
                    raise ValueError(f"Invalid experiment path {item}")
            if not row["entry"].endswith(".py") or not row["evidence"]:
                raise ValueError(f"Missing script or evidence for {key}")
            if task == "cross_task" and row["scores"]:
                raise ValueError(f"Historical transfer results cannot enter main table: {key}")
            row["source"] = path.stem
            records[key] = row
    if set(TASKS) != {task for task, _ in records}:
        raise ValueError("Incomplete task catalog")
    return [records[key] for key in sorted(records)]
