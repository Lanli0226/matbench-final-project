# 五階段獨立檢驗 RF 設定

[實驗金屬性](../README.md) · 1126 a6f001c2 · [Random Forest、Extra Trees](../../../matbench_expt_is_metal/src/rf_magpie/optimize_five.py)

## 資料與設計

4,921 筆實驗化學式與金屬標籤，Magpie 132 欄，官方五折，種子 5910、5911、5912。

以原 RF 為共同基準，各自測試內三折選門檻、葉節點最少 5 筆、每次分裂抽 32 欄、訓練折相關性去冗餘（絕對相關 ≥ 0.95）、Extra Trees。新增 105 次擬合。

## 結果與限制

五階段 BA 依序為 0.916162 ± 0.000188、0.908058 ± 0.000189、0.914701 ± 0.000585、0.914081 ± 0.000834、0.908854 ± 0.001782，誤差為跨種子母體 SD。

## 消融與對照

各階段相對原 RF 的 BA 差依序為 +0.167、−0.643、+0.021、−0.041、−0.564 個百分點。前四項依事前規則平手，Extra Trees 有退步趨勢。未串接設定。

## 硬體與計時

CPU，各階段 15 份 metrics.json 的 seconds 依序合計 159.00、67.04、193.08、73.34、35.93 秒，未重計原 RF。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_is_metal/src/rf_magpie/optimize_five.py) · [實驗設定與出處](../../catalog/metal.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 05_rf_optimization -- --help
~~~

## 原始紀錄

- [matbench_expt_is_metal/reports/rf_optimization_plan.md](../../../matbench_expt_is_metal/reports/rf_optimization_plan.md)
- [matbench_expt_is_metal/reports/rf_optimization_summary.md](../../../matbench_expt_is_metal/reports/rf_optimization_summary.md)
- [matbench_expt_is_metal/reports/rf_optimization_stage_01.md](../../../matbench_expt_is_metal/reports/rf_optimization_stage_01.md)
- [matbench_expt_is_metal/reports/rf_optimization_stage_02.md](../../../matbench_expt_is_metal/reports/rf_optimization_stage_02.md)
- [matbench_expt_is_metal/reports/rf_optimization_stage_03.md](../../../matbench_expt_is_metal/reports/rf_optimization_stage_03.md)
- [matbench_expt_is_metal/reports/rf_optimization_stage_04.md](../../../matbench_expt_is_metal/reports/rf_optimization_stage_04.md)
- [matbench_expt_is_metal/reports/rf_optimization_stage_05.md](../../../matbench_expt_is_metal/reports/rf_optimization_stage_05.md)
- [matbench_expt_is_metal/runs/rf_optimization/official-fivefold](../../../matbench_expt_is_metal/runs/rf_optimization/official-fivefold)
