# 局部配位與近鄰距離的增量效果

[MP 能隙](../README.md) · 1126 a6f001c2 · [HistGradientBoostingRegressor](../../../round2_mp.py)

## 資料與設計

106,113 筆晶體，固定官方五折與種子 5910，依序比較 132、138、146 欄。

沿用 150 輪、學習率 0.08、最多 31 葉的首輪模型及 138 欄基準預測。以最近鄰距離的 1.15 倍定義配位範圍，對最近鄰距離及配位數各取最小、平均、標準差與最大值。

## 結果與限制

132、138、146 欄 MAE 依序為 0.487782、0.485420、0.478473 eV。146 欄的 RMSE 為 0.740952 eV。折間離散程度均用五折母體標準差。

## 消融與對照

加入 6 欄晶胞特徵，配對 MAE 差為 −0.002362 ± 0.002288 eV，4/5 折改善。再加 8 欄局部特徵為 −0.006947 ± 0.002882 eV，5/5 折改善。無法分離距離與配位的個別貢獻。

## 硬體與計時

局部特徵前處理 21.659 秒。CPU 各限兩執行緒，132 與 146 欄並行，五折擬合各 25.432、25.858 秒，程序起訖差各 27.349、27.742 秒。138 欄沿用首輪。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../round2_mp.py) · [實驗設定與出處](../../catalog/baselines.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 02_local_structure_ablation -- --help
~~~

## 原始紀錄

- [reports/round2-mp.md](../../../reports/round2-mp.md)
- [runs/round2-mp/verification.json](../../../runs/round2-mp/verification.json)
- [runs/round2-mp/composition/events.jsonl](../../../runs/round2-mp/composition/events.jsonl)
- [runs/round2-mp/local/events.jsonl](../../../runs/round2-mp/local/events.jsonl)
- [runs/matbench_mp_gap/summary.json](../../../runs/matbench_mp_gap/summary.json)
