# 配對比較錯分材料（#5）

[實驗金屬性](../README.md) · 1126 a6f001c2 · [RF、TabPFN 3.5](../../../matbench_expt_is_metal/src/paired_error_analysis/analyze.py)

## 資料與設計

4,921 筆、Magpie 132 欄，官方及元素集合互斥各五折，種子 5910、5911、5912。

重讀兩模型 60 份折外預測，依材料 ID、切分與種子配對，核對標籤與折別，分為兩者皆對、僅一方正確、兩者皆錯。

## 結果與限制

TabPFN 相對 RF 每折淨修正官方 9.5 筆、分組 12.0 筆。BA 配對差分別為 +0.97 ± 0.05、+1.22 ± 0.06 個百分點，誤差為跨種子樣本 SD。沿用舊預測，無獨立重訓。

## 消融與對照

N/A

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/paired_error_analysis/analyze.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 09_paired_error_analysis -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/paired_error_analysis_protocol.md](../../../matbench_expt_is_metal/reports/paired_error_analysis_protocol.md)
- [matbench_expt_is_metal/reports/paired_error_analysis.md](../../../matbench_expt_is_metal/reports/paired_error_analysis.md)
- [matbench_expt_is_metal/runs/paired_error_analysis/v1-20261202/manifest.json](../../../matbench_expt_is_metal/runs/paired_error_analysis/v1-20261202/manifest.json)
- [matbench_expt_is_metal/runs/paired_error_analysis/v1-20261202](../../../matbench_expt_is_metal/runs/paired_error_analysis/v1-20261202)
