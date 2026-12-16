# 以晶體近鄰與距離預測 MP 能隙

[MP 能隙](../README.md) · 1126 a6f001c2 · [CGCNN](../../../train_mp_gap_fold0.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。每折保留 10% 內驗證，以 MAE 選模。

8 Å 內每原子最多 12 個鄰居，保留週期影像，三層閘控卷積後取平均。AdamW，batch 64，最多 80 epochs，耐心值 10。用 5910 比較學習率 0.001 與 0.0003，選定後再跑另外兩個種子。

## 結果與限制

三種子五折平均 MAE 0.2622 ± 0.0021 eV，集成 0.2405 eV。與組成 Transformer 同折同種子比較，15/15 組均較低。

## 消融與對照

固定邊長的配對消融另見 05_cgcnn_distance_ablation。

## 硬體與計時

單折單模型訓練與驗證累計為 RTX 5070 Ti 筆電版 1.3–2.0 小時、RTX 3090 1.3–1.9 小時。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_mp_gap_fold0.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 04_cgcnn -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary.json](../../../runs/neural-results/test-summary.json)
- [runs/neural-predictions/mp_gap-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-cgcnn.csv.gz)
- [prepare_neural_pilot.py](../../../prepare_neural_pilot.py)
