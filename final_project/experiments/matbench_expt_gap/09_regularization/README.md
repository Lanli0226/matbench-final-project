# 正則化能改善內驗證誤差嗎？

[實驗能隙](../README.md) · trent 5437bad2 · [Transformer](../../../regularize_expt_gap.py)

## 資料與設計

官方五折的內驗證集，種子 5910、5911、5912。未使用測試標籤。

dropout 0.1、0.3、0.5 × AdamW 權重衰減 0.01、0.1、1。固定各折學習率，batch 64，最多 80 epoch，耐心 10。每次用四折選參數，再比第五折。

## 結果與限制

原設定驗證 MAE 0.438 ± 0.003 eV，留一折挑參數後多 0.003 ± 0.003 eV。未見改善。

## 消融與對照

最大正則化把訓練與驗證差距從 0.161 降到 0.054 eV，但驗證 MAE 增至 0.514 eV。

## 硬體與計時

RTX 5070 Ti，新增 120 次訓練，沿用 15 次。時長 N/A。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../regularize_expt_gap.py) · [實驗設定與出處](../../catalog/trent.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 09_regularization -- --help
~~~

## 原始紀錄

- [reports/12-regularization.md](../../../reports/12-regularization.md)
- [runs/neural-results/regularization.json](../../../runs/neural-results/regularization.json)
- [train_neural_pilot.py](../../../train_neural_pilot.py)
