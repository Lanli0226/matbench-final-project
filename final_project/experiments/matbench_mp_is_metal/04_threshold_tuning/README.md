# 調整門檻能否減少窄能隙誤判

[MP 金屬性](../README.md) · 1126 a6f001c2 · [Transformer、CGCNN](../../../tune_metal_threshold.py)

## 資料與設計

106,113 筆 MP 晶體，官方五折，種子 5910、5911、5912。MP 金屬性與能隙使用不同官方切分。

看過主結果後，依各折內驗證平衡準確率選擇金屬機率或回歸能隙門檻，再評估外測。

## 結果與限制

分類器調整後 CGCNN 平衡準確率 0.8939、Transformer 0.8785。換用能隙回歸門檻只達 0.8906、0.8710。

## 消融與對照

從 0.5 改成調整後門檻，CGCNN 平衡準確率只提高 0.0003，窄能隙非金屬誤判率從 32.5% 升至 35.2%。Transformer 誤判率從 29.5% 升至 33.6%。

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../tune_metal_threshold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_is_metal --experiment 04_threshold_tuning -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/metal-threshold.json](../../../runs/neural-results/metal-threshold.json)
- [runs/neural-results/narrow-gap.json](../../../runs/neural-results/narrow-gap.json)
