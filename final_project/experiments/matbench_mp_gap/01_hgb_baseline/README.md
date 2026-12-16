# PBE 能隙的直方圖梯度提升樹基準

[MP 能隙](../README.md) · 1126 a6f001c2 · [HistGradientBoostingRegressor](../../../train_property.py)

## 資料與設計

106,113 筆晶體，Magpie 132 欄加 6 欄晶胞特徵，官方五折，種子 5910。

平方誤差，150 輪，學習率 0.08，最多 31 葉，每葉至少 20 筆，關閉早停。

## 結果與限制

MAE 0.485420 ± 0.004388 eV（五折平均 ± 折間母體標準差），RMSE 0.750740 eV。

## 消融與對照

N/A

## 硬體與計時

CPU 限兩執行緒，五折擬合合計 33.825 秒，訓練程序起訖差 211.777 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_property.py) · [實驗設定與出處](../../catalog/baselines.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 01_hgb_baseline -- --help
~~~

## 原始紀錄

- [reports/04-four-task-protocol.md](../../../reports/04-four-task-protocol.md)
- [reports/mp-preparation.json](../../../reports/mp-preparation.json)
- [reports/06-four-task-results.md](../../../reports/06-four-task-results.md)
- [runs/matbench_mp_gap/events.jsonl](../../../runs/matbench_mp_gap/events.jsonl)
- [runs/matbench_mp_gap/summary.json](../../../runs/matbench_mp_gap/summary.json)
- [reports/four-task-verification.json](../../../reports/four-task-verification.json)
