# 只用 MP 化學組成預測能隙

[MP 能隙](../README.md) · 1126 a6f001c2 · [Transformer](../../../train_mp_gap_fold0.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。每折保留 10% 內驗證，以 MAE 選模。

元素、原子分率及其對數，兩層四頭自注意力。AdamW，batch 64，最多 80 epochs，耐心值 10。用 5910 比較學習率 0.001 與 0.0003，選定後再跑另外兩個種子。

## 結果與限制

三種子五折平均 MAE 0.3599 ± 0.0032 eV，集成 0.3428 eV。只看組成無法區分同化學式的晶型。

## 消融與對照

N/A

## 硬體與計時

單折單模型訓練與驗證累計為 RTX 5070 Ti 筆電版 1.2–1.6 小時、RTX 3090 1.2–1.4 小時。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_mp_gap_fold0.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 03_transformer -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary.json](../../../runs/neural-results/test-summary.json)
- [runs/neural-predictions/mp_gap-transformer.csv.gz](../../../runs/neural-predictions/mp_gap-transformer.csv.gz)
- [prepare_neural_pilot.py](../../../prepare_neural_pilot.py)
