# 歷史紀錄（已撤下）｜MP 能隙遷移到實驗能隙

[跨任務研究](../README.md) · 1126 a6f001c2 · trent 已撤下，保留歷史紀錄 · [Transformer](../../../train_task_fold.py)

## 資料與設計

4,604 筆化學式，官方五折，種子 5910、5911、5912。

以 MP 能隙第 1 折權重初始化，與從頭訓練相同的兩組學習率、80 epochs 上限及 10 epochs 早停條件。

## 結果與限制

trent 5437bad2 已撤下遷移結果，不列入主表。1126 報告的 MAE 為 0.3530 ± 0.0019 eV。看過主測試成績後追加，2,822 筆化學式與 MP 重疊。

## 消融與對照

從頭訓練 MAE 0.4500 eV。未出現在 MP 的 1,782 筆僅從 0.416 降到 0.381 eV。

## 硬體與計時

N/A（RTX 5070 Ti 筆電版，無獨立計時）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_task_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task cross_task --experiment 02_transfer_expt_gap -- --help
~~~

## 原始紀錄

- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [reports/10-neural-results-trent.md](../../../reports/10-neural-results-trent.md)
- [runs/neural-results/test-summary-expt_gap-transfer.json](../../../runs/neural-results/test-summary-expt_gap-transfer.json)
- [runs/neural-results/expt-top10-transfer.json](../../../runs/neural-results/expt-top10-transfer.json)
