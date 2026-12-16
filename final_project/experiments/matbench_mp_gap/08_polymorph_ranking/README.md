# 辨識同一化學組成的不同晶型

[MP 能隙](../README.md) · 1126 a6f001c2 · [Transformer、CGCNN](../../../evaluate_mp_gap_test.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。同一外測折、同一化學式內共 95,982 對，排除 11,207 對真值相同者。

比較每對能隙大小順序。程式入口負責產生逐筆測試預測，原始神經網路排序彙整程式未隨資料保存。

## 結果與限制

84,775 對中，CGCNN 正確率 71.7% ± 0.6%，集成 73.4%。能隙差 > 0.5 eV 的 24,067 對提高至 90.3% ± 0.1%。Transformer 全部預測平手。

## 消融與對照

N/A

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../evaluate_mp_gap_test.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 08_polymorph_ranking -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/polymorph-ranking.json](../../../runs/neural-results/polymorph-ranking.json)
- [runs/neural-predictions/mp_gap-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-cgcnn.csv.gz)
- [runs/neural-predictions/mp_gap-transformer.csv.gz](../../../runs/neural-predictions/mp_gap-transformer.csv.gz)
