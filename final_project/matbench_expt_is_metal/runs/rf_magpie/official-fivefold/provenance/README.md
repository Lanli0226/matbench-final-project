# RF/Magpie：實驗金屬分類重現

本目錄屬於 `analysis/matbench_expt_is_metal` 分支。它重跑 RF/Magpie，並非先前 `trent` 的 HistGradientBoostingClassifier。只需本任務的原始資料，不使用另一任務的標籤。

- [事前規格與版本界線](protocol.md)
- [本次完整重現報告](runs/official-fivefold/report.md)
- [獨立驗證結果](runs/official-fivefold/verification.json)
- [官方榜單快照](sources/leaderboard_snapshot.json)
- [固定版來源連結與雜湊](sources/references.json)

## 從頭重跑

先切換到本目錄。資料可放在任何位置，`--data` 必須指向官方 `matbench_expt_is_metal.json.gz`，程式會核對雜湊。預設訓練三個固定種子、各五折、每次 500 棵樹；輸出目錄必須是新的，避免覆蓋已保存的證據。

```powershell
uv sync --frozen --python 3.12
uv run --frozen python test_run.py
uv run --frozen python run.py --data D:/Python/matbench/downloads/matbench/matbench_expt_is_metal.json.gz --output runs/replay-01
uv run --frozen python verify.py --data D:/Python/matbench/downloads/matbench/matbench_expt_is_metal.json.gz --output runs/replay-01
uv run --frozen python report.py --output runs/replay-01
```

若網路環境需要系統信任憑證，可用 `uv --system-certs sync --frozen --python 3.12`。不關閉 TLS 驗證。

原始官方切分、原 RF 保存預測與來源程式位於此 worktree 的 `matbench/`、`benchmarks/matbench_v0.1_rf/`。請保留 worktree 的目錄結構，不要只複製本目錄後丟失比較基準。

`uv.lock` 鎖定本次現代 Python 環境；歷史 sklearn／Automatminer 環境沒有恢復，因此報告稱為同方法的現代環境重跑，不保證完全重現原始隨機執行。所有種子均報告，不挑最好的一次。
