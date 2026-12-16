# TabPFN 在官方五折的直接與兩階段回歸（#14）

[實驗能隙](../README.md) · 1126 a6f001c2 · [TabPFN 3.5](../../../matbench_expt_gap/src/official_tabpfn.py)

## 資料與設計

4,604 筆 Magpie 132 欄。官方五折（18012019），各外折內三折選模，模型種子 5910。

T 直接回歸，TB 的分類及回歸分支共用權重。五個外折都選 0.5 硬門檻。按照元素集合配對重抽 10,000 次，逐折對齊既有榜單預測。

## 結果與限制

官方 MAE（平均 ± 折 SD）為 T 0.3521 ± 0.0266、TB 0.3087 ± 0.0302 eV。只是單一模型種子。TB 在 17 項中列第 3，因 #10 已用過同一官方切分，僅供參考。

## 消融與對照

TB 相對 T 的 MAE 下降 0.0434 eV（配對差 95% CI −0.0549 至 −0.0321）。相對 #10 的 HGB 兩階段模型下降 0.0479 eV。

## 硬體與計時

Colab Tesla T4 內折約 95.0 分鐘，外折約 13.8 分鐘。180 次內折及 15 次外折擬合，另有 1 次中斷重派。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_gap/src/official_tabpfn.py) · [實驗設定與出處](../../catalog/gap.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 06_tabpfn_official -- --help
~~~

## 原始紀錄

- [matbench_expt_gap/reports/issue14_protocol.md](../../../matbench_expt_gap/reports/issue14_protocol.md)
- [matbench_expt_gap/reports/issue14_protocol_amendment_01.md](../../../matbench_expt_gap/reports/issue14_protocol_amendment_01.md)
- [matbench_expt_gap/reports/issue12_results.md](../../../matbench_expt_gap/reports/issue12_results.md)
- [matbench_expt_gap/runs/issue14-official/selection.json](../../../matbench_expt_gap/runs/issue14-official/selection.json)
- [matbench_expt_gap/runs/issue14-official/verification.json](../../../matbench_expt_gap/runs/issue14-official/verification.json)
- [matbench_expt_gap/runs/issue14-official/outer_predictions.csv.gz](../../../matbench_expt_gap/runs/issue14-official/outer_predictions.csv.gz)
- [matbench_expt_gap/runs/issue14-official/leaderboard_compare.json](../../../matbench_expt_gap/runs/issue14-official/leaderboard_compare.json)
- [matbench_expt_gap/src/verify_official_tabpfn.py](../../../matbench_expt_gap/src/verify_official_tabpfn.py)
- [matbench_expt_gap/environments/tabpfn/uv.lock](../../../matbench_expt_gap/environments/tabpfn/uv.lock)
