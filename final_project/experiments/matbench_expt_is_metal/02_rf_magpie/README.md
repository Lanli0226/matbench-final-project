# 重現 RF/Magpie 金屬分類基準

[實驗金屬性](../README.md) · 1126 a6f001c2 · [Random Forest](../../../matbench_expt_is_metal/src/rf_magpie/run.py)

## 資料與設計

4,921 筆實驗化學式與金屬標籤，Magpie 132 欄，官方五折，種子 5910、5911、5912。

依化學式建立 Magpie，不填補、不縮放。每折 500 棵樹，金屬機率大於 0.5 判為金屬。

## 結果與限制

平衡準確率（BA）0.914490 ± 0.000628，機率 AUC 0.972574 ± 0.000113，均為三種子平均 ± 母體 SD。原榜單僅有硬標籤，BA 0.916659，無法比較機率 AUC。

## 消融與對照

N/A

## 硬體與計時

本機 CPU 2 jobs，15 次擬合與預測累計 86.75 秒，不含特徵生成及驗算。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/rf_magpie/run.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 02_rf_magpie -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/rf_magpie_protocol.md](../../../matbench_expt_is_metal/reports/rf_magpie_protocol.md)
- [matbench_expt_is_metal/reports/rf_magpie-official-fivefold.md](../../../matbench_expt_is_metal/reports/rf_magpie-official-fivefold.md)
- [matbench_expt_is_metal/runs/rf_magpie/official-fivefold](../../../matbench_expt_is_metal/runs/rf_magpie/official-fivefold)
