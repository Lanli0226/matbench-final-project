# 歷史紀錄（已撤下）｜MP 金屬性遷移到實驗金屬性

[跨任務研究](../README.md) · 1126 a6f001c2 · trent 已撤下，保留歷史紀錄 · [Transformer](../../../train_task_fold.py)

## 資料與設計

4,921 筆化學式，官方五折，種子 5910、5911、5912。

以 MP 金屬性第 1 折權重初始化，沿用從頭訓練的分層內驗證、兩組學習率及早停條件。

## 結果與限制

trent 5437bad2 已撤下遷移結果，不列入主表。1126 報告的 ROC-AUC 為 0.9630 ± 0.0014。看過主測試成績後追加，3,069 筆化學式與 MP 重疊。

## 消融與對照

從頭訓練 AUC 0.9540。未出現在 MP 的 1,852 筆由 0.958 變為 0.957，沒有改善。

## 硬體與計時

N/A（RTX 5070 Ti 筆電版，無獨立計時）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_task_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task cross_task --experiment 03_transfer_expt_is_metal -- --help
~~~

## 原始紀錄

- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [reports/10-neural-results-trent.md](../../../reports/10-neural-results-trent.md)
- [runs/neural-results/test-summary-expt_is_metal-transfer.json](../../../runs/neural-results/test-summary-expt_is_metal-transfer.json)
- [runs/neural-results/narrow-gap-expt-transfer.json](../../../runs/neural-results/narrow-gap-expt-transfer.json)
