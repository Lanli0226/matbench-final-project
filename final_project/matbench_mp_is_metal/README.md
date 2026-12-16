# matbench_mp_is_metal

本目錄集中管理此任務的分析與實驗成果，由目前的 `trent` 分支管理。原始分析來自 `analysis/matbench_mp_is_metal` 分支；原 worktree 保存在 `../.worktrees/matbench_mp_is_metal/`，其未提交內容亦保留。

| 目錄 | 內容 |
|---|---|
| `analyses/` | notebook、figures 圖表與 tables CSV |
| `reports/` | EDA 摘要、研究與重現報告 |
| `runs/` | 品質檢查、模型預測、指標與原始執行快照 |

- [分析 notebook](analyses/analysis.ipynb)
- [簡短分析](reports/eda_summary.md)

資料從 repository 的 `downloads/matbench/matbench_mp_is_metal.json.gz` 讀取。EDA 可使用 repository 根目錄既有 `.venv`。搬移保留原始計算結果；原 notebook 與摘要另存於 `runs/eda/provenance/`。完整來源／目的地與雜湊對照見 [搬移紀錄](../task-folder-migration.json)。
