# 跨機器、跨裝置重現測試

[MP 能隙](../README.md) · 1126 a6f001c2 · [Transformer、CGCNN](../../../evaluate_mp_gap_test.py)

## 資料與設計

MP 能隙第 2 折跨 GPU、第 0 折 CPU 與 GPU 比較。種子 5910、5911、5912。

相同資料雜湊與選模規格，對照三組同種子預測。第 0 折 CPU 版權重在 GPU 機器統一評分。

## 結果與限制

CGCNN 的第 2 折 RTX 5070 Ti 筆電版比 RTX 3090 平均高 0.015 eV，第 0 折 arm64 CPU 比 RTX 3090 高 0.016 eV。折數有限，不能推論固定裝置偏差。

## 消融與對照

N/A

## 硬體與計時

N/A

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../evaluate_mp_gap_test.py) · [實驗設定與出處](../../catalog/neural.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 10_device_comparison -- --help
~~~

## 原始紀錄

- [reports/08-neural-plan.md](../../../reports/08-neural-plan.md)
- [reports/10-neural-results.md](../../../reports/10-neural-results.md)
- [runs/neural-results/test-summary-fold2-A.json](../../../runs/neural-results/test-summary-fold2-A.json)
- [runs/neural-results/test-summary-C.json](../../../runs/neural-results/test-summary-C.json)
- [runs/neural-results/test-summary.json](../../../runs/neural-results/test-summary.json)
- [runs/neural-predictions/mp_gap-fold0-cpu-check-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-fold0-cpu-check-cgcnn.csv.gz)
- [runs/neural-predictions/mp_gap-fold0-cpu-check-transformer.csv.gz](../../../runs/neural-predictions/mp_gap-fold0-cpu-check-transformer.csv.gz)
- [runs/neural-predictions/mp_gap-fold2-machine-check-cgcnn.csv.gz](../../../runs/neural-predictions/mp_gap-fold2-machine-check-cgcnn.csv.gz)
- [runs/neural-predictions/mp_gap-fold2-machine-check-transformer.csv.gz](../../../runs/neural-predictions/mp_gap-fold2-machine-check-transformer.csv.gz)
