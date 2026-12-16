# 固定名額下的寬能隙選材與元素集合外推

[實驗能隙](../README.md) · 1126 a6f001c2 · [HistGradientBoostingRegressor / HistGradientBoostingClassifier](../../../screening_stability.py)

## 資料與設計

4,604 筆化學式，Magpie 132 欄，433 筆大於 3 eV。首輪官方五折種子 5910，第二輪另做元素集合互斥五折，種子 5910、5911、5912。

A 依預測能隙排序，B 依超過 3 eV 的機率排序。每折取前約 10%，共 464 席。固定 31 葉，另以內三折命中數選 15 或 31 葉，平手取 15。

## 結果與限制

首輪官方 A/B 命中 299/323 筆。第二輪內驗證選模後，官方為 293/326，元素集合互斥為 313/326。B 每折多命中 6.6 ± 2.5 與 2.6 ± 2.1 筆（折間樣本標準差）。三種子排名相同。

## 消融與對照

將固定 31 葉改成內驗證選模，官方 B 命中由 323 增至 326，分組 B 由 329 降至 326。分組與官方測試名單不同。

## 硬體與計時

單執行緒 CPU。首輪 A/B 五折擬合各 3.090/3.772 秒，合併起訖差 7.105 秒，含能隙基準。第二輪 30 組外折與種子起訖差 228.676 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../screening_stability.py) · [實驗設定與出處](../../catalog/baselines.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 02_wide_gap_screening -- --help
~~~

## 原始紀錄

- [reports/03-training.md](../../../reports/03-training.md)
- [reports/round2-screening.md](../../../reports/round2-screening.md)
- [train_screening.py](../../../train_screening.py)
- [runs/official-v1/events.jsonl](../../../runs/official-v1/events.jsonl)
- [runs/official-v1/summary.json](../../../runs/official-v1/summary.json)
- [runs/screening-round2/events.jsonl](../../../runs/screening-round2/events.jsonl)
- [runs/screening-round2/summary.json](../../../runs/screening-round2/summary.json)
- [runs/screening-round2/wide_misses.csv.gz](../../../runs/screening-round2/wide_misses.csv.gz)
- [verify_screening_stability.py](../../../verify_screening_stability.py)
