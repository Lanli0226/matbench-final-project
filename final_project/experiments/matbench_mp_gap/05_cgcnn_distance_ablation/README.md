# 移除原子間距離後的能隙誤差

[MP 能隙](../README.md) · 1126 a6f001c2 · [CGCNN](../../../ablate_cgcnn_distance.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。

保留近鄰關係和遮罩，所有有效邊固定為 4 Å。沿用完整模型各折的 0.001 學習率，AdamW，batch 64，上限 80 epochs，耐心值 10。

## 結果與限制

常數邊長 MAE 0.3478 ± 0.0055 eV，集成 0.3261 eV。只測過一種常數。

## 消融與對照

相較真實距離的 0.2622 eV，固定邊長使 MAE 平均增加 0.086 eV。15/15 組皆變差，配對差 0.070–0.110 eV。

## 硬體與計時

N/A（第 0、2、4 折使用 RTX 3090，第 1、3 折使用 RTX 5070 Ti 筆電版）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../ablate_cgcnn_distance.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 05_cgcnn_distance_ablation -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary-abl-A.json](../../../runs/neural-results/test-summary-abl-A.json)
- [runs/neural-results/test-summary-abl-B.json](../../../runs/neural-results/test-summary-abl-B.json)
- [runs/neural-results/test-summary.json](../../../runs/neural-results/test-summary.json)
- [runs/neural-predictions/mp_gap-constant-distance-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-constant-distance-cgcnn.csv.gz)
