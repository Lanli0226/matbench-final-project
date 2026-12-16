# 歷史紀錄（已撤下）｜MP 預訓練權重來源

[跨任務研究](../README.md) · 1126 a6f001c2 · trent 已撤下，保留歷史紀錄 · [Transformer](../../../train_task_fold.py)

## 資料與設計

MP 能隙與金屬性各自官方第 1 折，種子 5910。

沿用兩任務的組成 Transformer，學習率 0.001，取各自內驗證最佳權重供對應實驗任務初始化。能隙訓練見 train_mp_gap_fold0.py，金屬性見 train_task_fold.py。

## 結果與限制

trent 5437bad2 已撤下遷移結果，不列入主表。沿用已訓練模型，未另計獨立預訓練成績。後續微調使用額外 PBE 資料。

## 消融與對照

N/A

## 硬體與計時

N/A（沿用原訓練權重）

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_task_fold.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task cross_task --experiment 01_mp_pretraining -- --help
~~~

## 原始紀錄

- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [reports/10-neural-results-trent.md](../../../reports/10-neural-results-trent.md)
- [train_mp_gap_fold0.py](../../../train_mp_gap_fold0.py)
- [runs/neural-results/test-summary.json](../../../runs/neural-results/test-summary.json)
- [runs/neural-results/test-summary-mp_is_metal-A.json](../../../runs/neural-results/test-summary-mp_is_metal-A.json)
