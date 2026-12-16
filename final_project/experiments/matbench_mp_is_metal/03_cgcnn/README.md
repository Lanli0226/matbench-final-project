# 以晶體圖判斷 MP 金屬性

[MP 金屬性](../README.md) · 1126 a6f001c2 · [CGCNN](../../../train_task_fold.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。每折保留分層 10% 內驗證，以 ROC-AUC 選模。

8 Å 內每原子最多 12 個鄰居，保留週期影像，三層閘控卷積後取平均。AdamW，batch 64，最多 80 epochs，耐心值 10。用 5910 比較學習率 0.001 與 0.0003，選定後再跑另外兩個種子。

## 結果與限制

三種子五折平均 ROC-AUC 0.9535 ± 0.0006，集成 0.9594。較 Transformer 平均高 0.0070，15/15 組配對均較高，與前輪樹模型 0.9534 接近。

## 消融與對照

N/A

## 硬體與計時

N/A（第 0、2、4 折使用 RTX 3090，第 1、3 折使用 RTX 5070 Ti 筆電版）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_task_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_is_metal --experiment 03_cgcnn -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary-mp_is_metal-A.json](../../../runs/neural-results/test-summary-mp_is_metal-A.json)
- [runs/neural-results/test-summary-mp_is_metal-B.json](../../../runs/neural-results/test-summary-mp_is_metal-B.json)
- [runs/neural-predictions/mp_is_metal-cgcnn.csv.gz](../../../runs/neural-predictions/mp_is_metal-cgcnn.csv.gz)
