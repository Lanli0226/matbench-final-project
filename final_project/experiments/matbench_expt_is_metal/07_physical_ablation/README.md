# 移除五組物理描述子（#4）

[實驗金屬性](../README.md) · 1126 a6f001c2 · [RF、TabPFN 3.5](../../../matbench_expt_is_metal/src/physical_ablation/train.py)

## 資料與設計

4,921 筆、Magpie 132 欄，官方及元素集合互斥各五折，種子 5910、5911、5912。

RF 500 棵、TabPFN 8 個估計器。兩模型各重跑完整特徵，再逐組移除電負度、價電子、未填滿軌域、週期位置與質量、半徑與體積，合計 360 個外折。

## 結果與限制

移除未填滿軌域後，四種模型與切分組合的 BA、AUC、Brier 均變差。其餘各組 BA 變化在 ±0.3 個百分點內，方向不一致。

## 消融與對照

移除 30 欄未填滿軌域特徵，BA 下降 0.07 至 0.51 個百分點。分組 TabPFN 下降 0.51 個百分點，種子 SD 0.09、折間 SD 0.75 個百分點，無法推斷物理因果。

## 硬體與計時

Colab CPU 的 RF 180 折共 46 分鐘，T4 的 TabPFN 180 折共 120 分鐘。每折擬合加預測平均 7.1 與 23.6 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/physical_ablation/train.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 07_physical_ablation -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/physical_feature_ablation_protocol.md](../../../matbench_expt_is_metal/reports/physical_feature_ablation_protocol.md)
- [matbench_expt_is_metal/reports/physical_feature_ablation.md](../../../matbench_expt_is_metal/reports/physical_feature_ablation.md)
- [matbench_expt_is_metal/runs/physical_ablation/colab-20261201/table2.csv](../../../matbench_expt_is_metal/runs/physical_ablation/colab-20261201/table2.csv)
- [matbench_expt_is_metal/runs/physical_ablation/colab-20261201/verified_folds.csv](../../../matbench_expt_is_metal/runs/physical_ablation/colab-20261201/verified_folds.csv)
- [matbench_expt_is_metal/runs/physical_ablation/preregistered/feature_group_map.csv](../../../matbench_expt_is_metal/runs/physical_ablation/preregistered/feature_group_map.csv)
