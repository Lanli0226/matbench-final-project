# matbench_expt_gap

本目錄集中管理此任務的分析與實驗成果，由目前的 `trent` 分支管理。原始分析來自 `analysis/matbench_expt_gap` 分支；原 worktree 保存在 `../.worktrees/matbench_expt_gap/`，其未提交內容亦保留。

| 目錄 | 內容 |
|---|---|
| `analyses/` | notebook、figures 圖表與 tables CSV |
| `reports/` | EDA 摘要、研究與重現報告 |
| `runs/` | 品質檢查、模型預測、指標與原始執行快照 |

- [分析 notebook](analyses/analysis.ipynb)
- [簡短分析](reports/eda_summary.md)
- [排行榜方法整理](reports/leaderboard_methods.md)

資料從 repository 的 `downloads/matbench/matbench_expt_gap.json.gz` 讀取。EDA 可使用 repository 根目錄既有 `.venv`。搬移保留原始計算結果；原 notebook 與摘要另存於 `runs/eda/provenance/`。完整來源／目的地與雜湊對照見 [搬移紀錄](../task-folder-migration.json)。

## Issue #10 改善的 Colab 重現

Windows 本機先預檢舊 OOF、資料與切分。Colab CPU 重算三項資料並產生 Magpie 特徵，本機下載後重驗正式結果。[改善報告](reports/issue10_improvement.md) · [正式產物](runs/colab-issue10-improvement) · [匯入收據](runs/colab-issue10-improvement/import_receipt.json)

首跑因平坦解壓導致 transfer.py 推導根目錄時出現 IndexError，尚未產生備份。修正 notebook 後，依 repo 結構解壓，並把 final_project/matbench_expt_gap/src 放入 sys.path。第二次完成，Drive 存放於 MyDrive/matbench-issue10/expt-gap-improvement。

| 檔案 | SHA256 |
|---|---|
| 修正後 expt-gap-issue10-source.zip | 90e871dbb8b3a33ce75bc6f538e921ad4a672d683d02edbb9ca3de41426f367c |
| expt-gap-issue10-2026-12-05T090604.321173-0000.zip | b7d93c3cfc2da069b0099fc5181706108dbf0b3452cbefd251dcf0798e8d23b1 |

由 repo 根目錄用 Python 3.12 和 uv 執行。來源 ZIP 包含兩份官方資料、既有 OOF、程式及鎖檔，請放在私人位置。下列路徑與 SHA256 請替換成實際值。

~~~text
uv run --locked --project final_project/matbench_expt_gap python final_project/matbench_expt_gap/src/transfer.py source PATH_TO_SOURCE_ZIP
uv run --locked --project final_project/matbench_expt_gap python final_project/matbench_expt_gap/tests/check_colab_bootstrap.py PATH_TO_SOURCE_ZIP
~~~

1. 由使用者在 Colab 開啟 [改善 notebook](analyses/issue10_improvement_colab.ipynb) 並授權 Google Drive，填入來源 ZIP 的 SHA256，再上傳來源 ZIP。CPU runtime 即可。
2. 每 5 分鐘、每一階段完成及結束時，Drive 在 MyDrive/matbench-issue10/expt-gap-improvement 保存獨立 ZIP。每筆 ZIP 包含來源、執行紀錄、執行狀態和最近完成階段，寫入後由 Drive 讀回 SHA256。中斷後可在新 runtime 用同一來源包、最近通過 readback 的 ZIP 及其 SHA256 續跑。
3. 下載最後一筆 complete ZIP，記下 notebook 印出的結果和來源 SHA256；由本機用下列命令先驗算再匯入新目錄。原始資料與下載 ZIP 留在原處。

~~~text
uv run --locked --project final_project/matbench_expt_gap python final_project/matbench_expt_gap/src/verify.py PATH_TO_COMPLETE_ZIP --sha256 COMPLETE_SHA256 --source-sha256 SOURCE_SHA256 --import-to PATH_TO_NEW_RUN_DIR
~~~

本機輕量驗算可另選 TEMP_AUDIT_DIR，依序產生和驗證舊預測、資料與切分。下載與驗算無須模型憑證。

~~~text
uv run --locked --project final_project/matbench_expt_gap python final_project/matbench_expt_gap/src/prepare.py audit --output TEMP_AUDIT_DIR
uv run --locked --project final_project/matbench_expt_gap python final_project/matbench_expt_gap/src/verify.py TEMP_AUDIT_DIR
~~~

## Issue #10 實驗（hurdle vs 直接回歸）

原始資料不入庫，先下載並核對 SHA256 `783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2`：`curl -fL https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz -o downloads/matbench/matbench_expt_gap.json.gz`。Magpie 特徵與切分由改善階段產生並已入庫（`runs/colab-issue10-improvement/`），執行程式啟動時核對其雜湊。

規格 [protocol v3](reports/issue10_protocol.md)，結果 [issue10_results.md](reports/issue10_results.md)，產物 `runs/myLinux-real-20261205/`。執行環境為 [`environments/experiment`](environments/experiment/uv.lock)（含 CatBoost 1.2.10）。CPU 在 Linux 以 4 核執行；`RUN` 為新目錄。

~~~text
uv run --locked --project final_project/matbench_expt_gap/environments/experiment python final_project/matbench_expt_gap/src/experiment.py inner --run RUN --workers 4
# 核對 RUN/selection.json 的 SHA256 後才開外測
uv run --locked --project final_project/matbench_expt_gap/environments/experiment python final_project/matbench_expt_gap/src/experiment.py outer --run RUN --workers 4 --sealed-sha SELECTION_SHA256
uv run --locked --project final_project/matbench_expt_gap/environments/experiment python final_project/matbench_expt_gap/src/experiment.py summarize --run RUN
uv run --locked --project final_project/matbench_expt_gap/environments/experiment python final_project/matbench_expt_gap/src/verify_experiment.py RUN
uv run --locked --project final_project/matbench_expt_gap/environments/experiment python final_project/matbench_expt_gap/src/figures.py RUN FIGURE_DIR
~~~

在 Linux 上以 `taskset -c 0,2,4,6` 前置可固定核心。無外網主機改用 `uv export --locked --no-emit-project` 產生的 requirements 與事先下載的 wheel，以 `pip --no-index --require-hashes` 安裝（見結果報告「重現」）。加 `--smoke` 以合成標籤測試流程，輸出不可合併。
