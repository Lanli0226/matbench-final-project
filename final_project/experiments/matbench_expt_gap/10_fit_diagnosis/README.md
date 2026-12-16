# 訓練與內驗證差距

[實驗能隙](../README.md) · trent 5437bad2 · [Transformer / CGCNN](../../../diagnose_fit.py)

## 資料與設計

四任務既有檢查點與內驗證切分，實驗能隙為重點。

依最佳 epoch 權重重算訓練及驗證指標。

## 結果與限制

實驗能隙從頭訓練的 MAE 為 0.276 eV，驗證 MAE 為 0.438 eV。

## 消融與對照

N/A

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../diagnose_fit.py) · [實驗設定與出處](../../catalog/trent.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 10_fit_diagnosis -- --help
~~~

## 原始紀錄

- [runs/neural-results/fit-diagnosis.json](../../../runs/neural-results/fit-diagnosis.json)
- [reports/12-regularization.md](../../../reports/12-regularization.md)
