# 同成分晶型的排序能力

[MP 能隙](../README.md) · 1126 a6f001c2 · #19 · [TabPFN v3.5](../../../experiments/issue19/polymorph.py)

## 資料與設計

同一官方測試折、同一最簡化學式共 95,982 對。

扣除 11,207 對真值平手，預測平手算錯。以三種子的原始預測評估。

## 結果與限制

84,775 對有效比較，S146 排對 79.78%。此分析在評分後追加。

## 消融與對照

C132 只排對 0.033%，同組成輸入幾乎都打平。

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../experiments/issue19/polymorph.py) · [實驗設定與出處](../../catalog/issue19.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 11_tabpfn_polymorph -- --help
~~~

## 原始紀錄

- [reports/11-mp-tabpfn.md](../../../reports/11-mp-tabpfn.md)
- [runs/issue19/polymorph-ranking.json](../../../runs/issue19/polymorph-ranking.json)
