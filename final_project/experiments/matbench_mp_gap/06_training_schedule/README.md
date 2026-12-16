# 延長訓練與餘弦學習率排程

[MP 能隙](../README.md) · 1126 a6f001c2 · [Transformer、CGCNN](../../../train_schedule_fold.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。看過主測試分數後追加。

沿用主實驗各折學習率。固定學習率自第 80 個 epoch 續跑到 200，耐心值 20。餘弦排程從頭跑 150 epochs，耐心值 30。

## 結果與限制

延長訓練與餘弦重訓的 MAE 分別為 CGCNN 0.2422 ± 0.0023、0.2352 ± 0.0011 eV，Transformer 0.3393 ± 0.0020、0.3242 ± 0.0039 eV。

## 消融與對照

延長訓練使 CGCNN 降低 0.020 eV，餘弦重訓再降 0.007 eV，但訓練長度、起點與部分硬體也有變化，無法單獨歸因於排程。

## 硬體與計時

N/A（延長訓練用原機器，餘弦重訓全用 RTX 3090）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_schedule_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 06_training_schedule -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [extend_mp_gap.py](../../../extend_mp_gap.py)
- [runs/neural-results/test-summary-ext-A.json](../../../runs/neural-results/test-summary-ext-A.json)
- [runs/neural-results/test-summary-ext-B.json](../../../runs/neural-results/test-summary-ext-B.json)
- [runs/neural-results/test-summary-cosine.json](../../../runs/neural-results/test-summary-cosine.json)
- [runs/neural-predictions/mp_gap-extended-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-extended-cgcnn.csv.gz)
- [runs/neural-predictions/mp_gap-extended-transformer.csv.gz](../../../runs/neural-predictions/mp_gap-extended-transformer.csv.gz)
- [runs/neural-predictions/mp_gap-cosine-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-cosine-cgcnn.csv.gz)
- [runs/neural-predictions/mp_gap-cosine-transformer.csv.gz](../../../runs/neural-predictions/mp_gap-cosine-transformer.csv.gz)
