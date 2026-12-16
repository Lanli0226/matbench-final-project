# 實驗金屬性的直方圖梯度提升樹基準

[實驗金屬性](../README.md) · 1126 a6f001c2 · [HistGradientBoostingClassifier](../../../train_property.py)

## 資料與設計

4,921 筆化學式，其中 2,451 筆為金屬，Magpie 132 欄，官方五折，種子 5910。

對數損失，150 輪，學習率 0.08，最多 31 葉，每葉至少 20 筆，關閉早停。以金屬機率算 AUC，分類門檻為 p > 0.5。

## 結果與限制

ROC-AUC 0.972633 ± 0.001819（五折平均 ± 折間母體標準差），平衡準確率 0.9138，F1 0.9127。

## 消融與對照

N/A

## 硬體與計時

CPU 限兩執行緒，五折擬合合計 3.165 秒，訓練程序起訖差 3.375 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_property.py) · [實驗設定與出處](../../catalog/baselines.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 01_hgb_baseline -- --help
~~~

## 原始紀錄

- [reports/04-four-task-protocol.md](../../../reports/04-four-task-protocol.md)
- [reports/expt-metal-preparation.json](../../../reports/expt-metal-preparation.json)
- [reports/06-four-task-results.md](../../../reports/06-four-task-results.md)
- [runs/matbench_expt_is_metal/events.jsonl](../../../runs/matbench_expt_is_metal/events.jsonl)
- [runs/matbench_expt_is_metal/summary.json](../../../runs/matbench_expt_is_metal/summary.json)
- [reports/four-task-verification.json](../../../reports/four-task-verification.json)
