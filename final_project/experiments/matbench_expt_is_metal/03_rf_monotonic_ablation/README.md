# 限制金屬機率隨電負度差單調下降

[實驗金屬性](../README.md) · 1126 a6f001c2 · [Random Forest](../../../matbench_expt_is_metal/src/rf_magpie/ablate_monotonic.py)

## 資料與設計

4,921 筆實驗化學式與金屬標籤，Magpie 132 欄，官方五折，種子 5910、5911、5912。

每組 500 棵樹，採 bootstrap、Gini、每次分裂 11 欄。兩組各訓練 15 次。

## 結果與限制

單調 RF 的 BA 0.913475 ± 0.000509，AUC 0.972532 ± 0.000060，誤差為跨種子母體 SD。

## 消融與對照

只對第 44 號欄位（電負度範圍，從 0 起算）設定非遞增約束。相較原 RF，BA 變化 −0.1015 ± 0.1037 個百分點，依原規格判為平手。

## 硬體與計時

CPU 2 jobs，兩組各 15 次擬合與預測累計為基準 125.14 秒、單調限制 135.05 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/rf_magpie/ablate_monotonic.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 03_rf_monotonic_ablation -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/rf_monotonic_protocol.md](../../../matbench_expt_is_metal/reports/rf_monotonic_protocol.md)
- [matbench_expt_is_metal/reports/rf_monotonic_ablation.md](../../../matbench_expt_is_metal/reports/rf_monotonic_ablation.md)
- [matbench_expt_is_metal/runs/rf_monotonic/official-fivefold](../../../matbench_expt_is_metal/runs/rf_monotonic/official-fivefold)
