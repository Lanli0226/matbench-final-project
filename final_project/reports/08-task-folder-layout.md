# 任務資料夾整理與證據保存

日期：2026-11-25。此工作只整理路徑與驗證既有成果，沒有啟動新的官方訓練實驗。遵循專題 README 原有要求，保留資料來源、官方切分、種子、環境鎖檔、逐筆預測與驗算紀錄，區分已驗證與待驗證事項。

## 現在的成果位置

四個任務分別位於 `final_project/matbench_expt_gap/`、`matbench_expt_is_metal/`、`matbench_mp_gap/`、`matbench_mp_is_metal/`，由目前 `trent` 分支管理。

| 子目錄 | 用途 |
|---|---|
| `analyses/analysis.ipynb` | 可重跑的 EDA 程式，保留先前執行輸出，路徑已更新 |
| `analyses/figures/` | EDA 與模型結果圖表 |
| `analyses/tables/` | 元素、族、週期、區塊及分組統計 CSV |
| `reports/` | EDA 摘要、方法調查、事前規格與模型重現報告 |
| `runs/eda/` | 原品質檢查與原始已執行 notebook／摘要快照 |
| `runs/rf_magpie/official-fivefold/` | 實驗金屬分類的 15 份測試預測、指標、環境與事件紀錄 |
| `src/rf_magpie/` | 整理後可執行的 RF 訓練、獨立驗算、報告程式與小型測試 |

金屬分類任務的 `pyproject.toml`、`uv.lock` 位於任務根目錄，已依鎖檔重新建立本機環境。其餘 EDA 沿用 repository 根目錄 `.venv`，原始資料共用 `downloads/matbench/`。

## Git 與原始實驗來源

四個完整 Git worktree 使用 `git worktree move` 移到 `final_project/.worktrees/任務名稱/`，各分支、HEAD 與未提交內容保留。`.worktrees/` 已列入本機成果的 Git 忽略規則。集中成果是整理後的工作入口，原 worktree 供分支歷史及未提交內容追溯，不將其改稱新的重現實驗。

既有 RF 的 `environment.json` 不修改：裡面的 runner、protocol、鎖檔指紋仍對應實際執行時的內容。原始程式與文件保存於該 run 的 `provenance/`；整理後的獨立驗算改為核對這些原執行快照。新訓練程式也會替新的 run 保存快照。

`runs/` 與 CSV 的 Git attributes 保留原始位元組，避免換行自動轉換改變歷史證據。來源、目的地及逐檔 SHA256 見 [搬移紀錄](../task-folder-migration.json)。

## 已完成的檢查

- 搬移前逐檔複製與雜湊核對；Git 搬移後再次核對完整來源與不可變目的檔案。
- 四份 notebook 更新輸出目錄，語法與輸出路徑檢查通過；先前數值與圖片輸出保留，原 notebook 另存快照。
- 新目錄的 RF 三項小型檢查通過；獨立重讀官方標籤驗證三個種子、各 4,921 筆五折預測，指標不變（BA 0.914490、AUC 0.972574）。
- 各任務 README、有效報告、圖表與證據連結檢查；Git worktree 的分支與 HEAD 保留。

## 未執行與限制

沒有重新產生四份 EDA 數據、重跑官方模型訓練、重算全部期末專題實驗，或重新進行口頭簡報驗收。保留的歷史 notebook 輸出與原環境路徑屬當時的執行紀錄；目前重跑應使用各任務 README。原四任務基準、第二輪實驗、PDF 報告的共用目錄保留，避免改動既有重現入口。

OpenAI Codex 協助檔案盤點、路徑整理、Git worktree 搬移與驗證。本次未 commit 或 push。
