# 固定金屬召回率後的窄能隙誤判

[MP 金屬性](../README.md) · trent 5437bad2 · [HGB / CGCNN / Transformer](../../../compare_metal_recall.py)

## 資料與設計

106,113 筆 MP 結構，含 10,486 筆窄能隙非金屬。

各種子用測試標籤把金屬召回率對齊樹模型的 82.32%。僅供評分後診斷，不能用來部署門檻。

## 結果與限制

窄能隙誤判率為 HGB 24.09%、CGCNN 22.97%、Transformer 27.69%。

## 消融與對照

CGCNN 在固定門檻 0.5 的誤判率為 32.49%，召回率為 86.98%。

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../compare_metal_recall.py) · [實驗設定與出處](../../catalog/trent.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_is_metal --experiment 07_matched_recall -- --help
~~~

## 原始紀錄

- [runs/neural-results/metal-matched-recall.json](../../../runs/neural-results/metal-matched-recall.json)
- [runs/neural-predictions](../../../runs/neural-predictions)
- [reports/11-project-summary.md](../../../reports/11-project-summary.md)
