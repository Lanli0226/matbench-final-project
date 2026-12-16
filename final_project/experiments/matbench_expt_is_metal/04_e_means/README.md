# 加入 e-means 群中心距離

[實驗金屬性](../README.md) · 1126 a6f001c2 · [Random Forest + Faiss e-means](../../../matbench_expt_is_metal/src/rf_magpie/ablate_e_means.py)

## 資料與設計

4,921 筆實驗化學式與金屬標籤，Magpie 132 欄，官方五折，種子 5910、5911、5912。

只在訓練折標準化並擬合 16 群、5 輪 e-means。兩組 RF 均為 500 棵樹，每次分裂抽 11 欄。

## 結果與限制

加入距離後 BA 0.911710 ± 0.000690，AUC 0.970796 ± 0.000126，誤差為跨種子母體 SD。

## 消融與對照

在原 132 欄後加 16 個群中心平方距離，BA 變化 −0.278 ± 0.110 個百分點，依折間波動規則判為平手。未比較一般 k-means。

## 硬體與計時

本機 CPU，15 次表示建構合計 2.00 秒。兩組各 15 次 RF 擬合與預測分別合計 73.68 和 89.95 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/rf_magpie/ablate_e_means.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 04_e_means -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/e_means_protocol.md](../../../matbench_expt_is_metal/reports/e_means_protocol.md)
- [matbench_expt_is_metal/reports/e_means_classification.md](../../../matbench_expt_is_metal/reports/e_means_classification.md)
- [matbench_expt_is_metal/runs/rf_e_means/official-fivefold](../../../matbench_expt_is_metal/runs/rf_e_means/official-fivefold)
