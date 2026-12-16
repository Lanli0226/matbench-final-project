# 小樣本試跑與中斷接續

[MP 能隙](../README.md) · 1126 a6f001c2 · [Transformer、CGCNN](../../../train_neural_pilot.py)

## 資料與設計

官方第 0 折的 1,843 筆訓練與 205 筆內驗證，種子 5910。

AdamW，batch 32，學習率 0.001。兩模型各跑 3 epochs，在第 20 步中斷後繼續到 174 步，與連續訓練比對。

## 結果與限制

Transformer、CGCNN 末輪內驗證 MAE 各 0.7739、0.7996 eV。兩模型接續後權重都與連續訓練逐值一致。未用外測。

## 消融與對照

N/A

## 硬體與計時

arm64 CPU 資料準備 8.94 秒。三輪純訓練累計 Transformer 0.574 秒、CGCNN 4.630 秒，驗證另計。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../train_neural_pilot.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 09_neural_pilot -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [reports/09-neural-pilot.md](../../../reports/09-neural-pilot.md)
- [runs/neural-pilot/transformer-cpu.json](../../../runs/neural-pilot/transformer-cpu.json)
- [runs/neural-pilot/cgcnn-cpu.json](../../../runs/neural-pilot/cgcnn-cpu.json)
- [runs/neural-pilot/preparation.json](../../../runs/neural-pilot/preparation.json)
- [colab_mp_gap_pilot.ipynb](../../../colab_mp_gap_pilot.ipynb)
