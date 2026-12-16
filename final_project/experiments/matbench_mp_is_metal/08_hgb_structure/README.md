# 樹模型的結構特徵對照

[MP 金屬性](../README.md) · 1126 a6f001c2 · #19 · [HGB](../../../experiments/issue19/baseline.py)

## 資料與設計

MP 金屬性官方五折，同一筆材料的 C132 與 S146。

使用首輪固定訓練設定，各表示五折，與 TabPFN 共用輸入。

## 結果與限制

ROC AUC 0.94937 → 0.95483。

## 消融與對照

加入結構特徵後 AUC 增加 0.00546。

## 硬體與計時

CPU 雙執行緒，五折事件起訖時間 C132 114.31 秒、S146 89.45 秒。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../experiments/issue19/baseline.py) · [實驗設定與出處](../../catalog/issue19.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_is_metal --experiment 08_hgb_structure -- --help
~~~

## 原始紀錄

- [reports/11-mp-tabpfn.md](../../../reports/11-mp-tabpfn.md)
- [runs/issue19/hgb-metal](../../../runs/issue19/hgb-metal)
- [train_property.py](../../../train_property.py)
