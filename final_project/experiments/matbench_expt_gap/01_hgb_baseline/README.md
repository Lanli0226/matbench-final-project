# 實驗能隙的直方圖梯度提升樹基準

[實驗能隙](../README.md) · 1126 a6f001c2 · [HistGradientBoostingRegressor](../../../train_screening.py)

## 資料與設計

4,604 筆化學式，132 欄 Magpie，官方五折，種子 5910。

平方誤差，150 輪，學習率 0.08，最多 31 葉，每葉至少 20 筆，關閉早停。採首輪選材實驗的 A 模型。

## 結果與限制

MAE 0.436169 ± 0.023854 eV（五折平均 ± 折間母體標準差），RMSE 0.8157 eV。692 筆負預測依規格保留。

## 消融與對照

N/A

## 硬體與計時

單執行緒 CPU，A 五折擬合合計 3.090 秒。與選材 B 共用的首輪起訖時間差為 7.105 秒，勿重複累計。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_screening.py) · [實驗設定與出處](../../catalog/baselines.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 01_hgb_baseline -- --help
~~~

## 原始紀錄

- [reports/03-training.md](../../../reports/03-training.md)
- [reports/04-four-task-protocol.md](../../../reports/04-four-task-protocol.md)
- [reports/06-four-task-results.md](../../../reports/06-four-task-results.md)
- [runs/official-v1/events.jsonl](../../../runs/official-v1/events.jsonl)
- [runs/official-v1/summary.json](../../../runs/official-v1/summary.json)
- [reports/four-task-verification.json](../../../reports/four-task-verification.json)
