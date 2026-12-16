# 元素集合互斥切分與調參比較（#3）

[實驗金屬性](../README.md) · 1126 a6f001c2 · [RF、CatBoost、TabICL v2、TabPFN 3.5](../../../matbench_expt_is_metal/src/grouped_classifier/train.py)

## 資料與設計

4,921 筆、Magpie 132 欄，官方及元素集合互斥各五折，種子 5910、5911、5912。共 3,894 組元素集合。

固定四模型，另為 RF 和 CatBoost 各搜尋 12 組參數。用內三折 BA 選設定，同分再比較 AUC。共驗算 180 個外折，其中 60 個沿用既有官方預測。

## 結果與限制

分組 TabPFN 的 BA 0.920201 ± 0.000656、AUC 0.973787 ± 0.000425，誤差為跨種子樣本 SD。分組 BA 比 TabICL 高 0.231 個百分點，低於折間 SD 0.335 個百分點。

## 消融與對照

元素集合重疊從 1,450 筆降至 0。相較官方切分，分組 BA 平均下降 0.366 至 0.650 個百分點。兩種切分的折組成不同。

## 硬體與計時

跨 Colab CPU 與 T4 時段。costs.csv 內驗證累計 54,576.90 秒，新增外折擬合 2,234.27 秒、預測 552.60 秒，未加計沿用的外折。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/grouped_classifier/train.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 08_grouped_classifier -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/grouped_classifier_protocol.md](../../../matbench_expt_is_metal/reports/grouped_classifier_protocol.md)
- [matbench_expt_is_metal/reports/grouped_classifier_comparison.md](../../../matbench_expt_is_metal/reports/grouped_classifier_comparison.md)
- [matbench_expt_is_metal/runs/grouped_classifier/splits.json](../../../matbench_expt_is_metal/runs/grouped_classifier/splits.json)
- [matbench_expt_is_metal/runs/grouped_classifier/verified-180/report.md](../../../matbench_expt_is_metal/runs/grouped_classifier/verified-180/report.md)
- [matbench_expt_is_metal/runs/grouped_classifier/verified-180/costs.csv](../../../matbench_expt_is_metal/runs/grouped_classifier/verified-180/costs.csv)
- [matbench_expt_is_metal/runs/grouped_classifier/verified-180/verified_folds.csv](../../../matbench_expt_is_metal/runs/grouped_classifier/verified-180/verified_folds.csv)
