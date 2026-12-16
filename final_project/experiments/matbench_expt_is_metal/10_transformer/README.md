# 用實驗化學式判斷金屬性

[實驗金屬性](../README.md) · 1126 a6f001c2 · [Transformer](../../../train_task_fold.py)

## 資料與設計

4,921 筆化學式，官方五折，種子 5910、5911、5912。每折保留分層 10% 內驗證，以 ROC-AUC 選模。

元素、原子分率及其對數，兩層四頭自注意力。AdamW，batch 64，最多 80 epochs，耐心值 10。用 5910 比較學習率 0.001 與 0.0003，選定後再跑另外兩個種子。

## 結果與限制

三種子五折平均 ROC-AUC 0.9540 ± 0.0022，低於前輪樹模型的 0.9726。集成 AUC 0.9624，門檻 0.5 的集成平衡準確率 0.8972。

## 消融與對照

N/A

## 硬體與計時

N/A（RTX 5070 Ti 筆電版，無獨立耗時紀錄）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_task_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 10_transformer -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary-expt_is_metal.json](../../../runs/neural-results/test-summary-expt_is_metal.json)
- [runs/neural-predictions/expt_is_metal-transformer.csv.gz](../../../runs/neural-predictions/expt_is_metal-transformer.csv.gz)
