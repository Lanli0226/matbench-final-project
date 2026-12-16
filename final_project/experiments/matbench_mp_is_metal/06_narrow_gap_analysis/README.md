# 比較窄能隙非金屬的誤判率

[MP 金屬性](../README.md) · 1126 a6f001c2 · [Transformer、CGCNN](../../../analyze_round3.py)

## 資料與設計

官方五折，種子 5910、5911、5912。MP 逐列配對，實驗資料只比對兩任務共有的化學式。

門檻為金屬機率 > 0.5。按真實能隙切為 (0, 0.5]、(0.5, 3]、> 3 eV，計算各段非金屬誤判率。

## 結果與限制

MP 10,486 筆窄能隙樣本中，CGCNN、Transformer 平均誤判率各 32.5%、29.5%，前輪樹模型為 24.1%。實驗資料同段 272 筆中 Transformer 為 12.9%。

## 消融與對照

N/A

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../analyze_round3.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_is_metal --experiment 06_narrow_gap_analysis -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/narrow-gap.json](../../../runs/neural-results/narrow-gap.json)
- [reports/06-four-task-results.md](../../../reports/06-four-task-results.md)
- [runs/neural-predictions/mp_is_metal-cgcnn.csv.gz](../../../runs/neural-predictions/mp_is_metal-cgcnn.csv.gz)
- [runs/neural-predictions/mp_is_metal-transformer.csv.gz](../../../runs/neural-predictions/mp_is_metal-transformer.csv.gz)
- [runs/neural-predictions/expt_is_metal-transformer.csv.gz](../../../runs/neural-predictions/expt_is_metal-transformer.csv.gz)
