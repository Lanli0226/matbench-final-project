# 用實驗化學式預測能隙

[實驗能隙](../README.md) · 1126 a6f001c2 · [Transformer](../../../train_task_fold.py)

## 資料與設計

4,604 筆化學式，官方五折，種子 5910、5911、5912。每折保留 10% 內驗證，以 MAE 選模。

元素、原子分率及其對數，兩層四頭自注意力。AdamW，batch 64，最多 80 epochs，耐心值 10。用 5910 比較學習率 0.001 與 0.0003，選定後再跑另外兩個種子。

## 結果與限制

三種子五折平均 MAE 0.4500 ± 0.0082 eV，集成 0.4263 eV。每折選前 10%，共 464 名，命中能隙 > 3 eV 者 265 ± 5.6 筆，低於前輪機率排序的 323 筆。

## 消融與對照

N/A

## 硬體與計時

N/A（RTX 5070 Ti 筆電版，無獨立耗時紀錄）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_task_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 08_transformer -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary-expt_gap.json](../../../runs/neural-results/test-summary-expt_gap.json)
- [runs/neural-predictions/expt_gap-transformer.csv.gz](../../../runs/neural-predictions/expt_gap-transformer.csv.gz)
- [runs/neural-results/expt-top10.json](../../../runs/neural-results/expt-top10.json)
- [analyze_round3.py](../../../analyze_round3.py)
