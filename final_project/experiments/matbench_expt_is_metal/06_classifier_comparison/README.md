# 固定 Magpie 特徵比較四種分類器

[實驗金屬性](../README.md) · 1126 a6f001c2 · [RF、CatBoost、TabICL v2、TabPFN 3.5](../../../matbench_expt_is_metal/src/classifier_comparison/run.py)

## 資料與設計

4,921 筆實驗化學式與金屬標籤，Magpie 132 欄，官方五折，種子 5910、5911、5912。

固定金屬判定門檻 p > 0.5。RF 500 棵，CatBoost 1,500 輪、深度 6、學習率 0.03，TabICL 與 TabPFN 各 8 個估計器。

## 結果與限制

TabPFN 的 BA 0.924180 ± 0.000402，AUC 0.978369 ± 0.000334。TabICL 的 BA 0.921544 ± 0.001738。誤差為跨種子樣本 SD，計算預算不同。

## 消融與對照

僅更換分類器。相對 RF，CatBoost、TabICL、TabPFN 的 BA 分別改變 −0.149、+0.705、+0.969 個百分點。兩種預訓練模型間差距小於折間波動。

## 硬體與計時

Colab，每模型 15 次擬合／預測累計秒數。CPU 的 RF 98.96／2.61、CatBoost 352.33／0.11，T4 的 TabICL 48.31／179.66、TabPFN 18.11／361.50。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/classifier_comparison/run.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 06_classifier_comparison -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/classifier_comparison_protocol.md](../../../matbench_expt_is_metal/reports/classifier_comparison_protocol.md)
- [matbench_expt_is_metal/reports/classifier_comparison_colab.md](../../../matbench_expt_is_metal/reports/classifier_comparison_colab.md)
- [matbench_expt_is_metal/runs/classifier_comparison/colab-t4-20261126/verified_summary.json](../../../matbench_expt_is_metal/runs/classifier_comparison/colab-t4-20261126/verified_summary.json)
- [matbench_expt_is_metal/runs/classifier_comparison/colab-t4-20261126/verified_folds.csv](../../../matbench_expt_is_metal/runs/classifier_comparison/colab-t4-20261126/verified_folds.csv)
