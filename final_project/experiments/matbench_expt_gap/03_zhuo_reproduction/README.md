# 重現 Zhuo 兩階段模型並移植到官方五折

[實驗能隙](../README.md) · 1126 a6f001c2 · [RBF SVC + SVR](../../../round2_zhuo.py)

## 資料與設計

作者的分類與回歸表分別以種子 15 留出 10%。另用作者元素表為 Matbench 4,604 筆化學式建立 136 欄描述子，按官方五折重訓。

訓練集標準化。SVC 先分金屬與非金屬，SVR 僅擬合正能隙。兩者 γ 均為 0.01，C 各為 10^1.5 和 10，SVR ε 為 0.1。官方資料的缺值以折內訓練中位數補齊。

## 結果與限制

作者切分分類準確率 0.8963，低於論文 0.92，獨立 SVR 的 RMSE 為 0.4409 eV。官方五折端到端 MAE 0.396894 ± 0.018490 eV（折間母體標準差），RMSE 1.0029 eV，寬能隙命中 301/464。兩套評分母體不同。

## 消融與對照

N/A

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../round2_zhuo.py) · [實驗設定與出處](../../catalog/baselines.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 03_zhuo_reproduction -- --help
~~~

## 原始紀錄

- [reports/round2-zhuo.md](../../../reports/round2-zhuo.md)
- [requirements-zhuo.txt](../../../requirements-zhuo.txt)
- [runs/zhuo-round2/summary.json](../../../runs/zhuo-round2/summary.json)
- [runs/zhuo-round2/oof.csv.gz](../../../runs/zhuo-round2/oof.csv.gz)
