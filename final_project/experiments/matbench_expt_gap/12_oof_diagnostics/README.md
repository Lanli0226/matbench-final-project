# 舊預測的誤差分解與特徵準備（#10 前置分析）

[實驗能隙](../README.md) · 1126 a6f001c2 · [HGB、Zhuo SVC/SVR](../../../matbench_expt_gap/src/prepare.py)

## 資料與設計

官方五折既有折外預測 4,604 筆，其中零能隙 2,450 筆、正值 2,154 筆。另按元素集合以種子 5910 產生外五折、內三折。

按真實能隙分解舊預測誤差，核對重複組成及各折交集，建立 132 欄 Magpie 矩陣。這個步驟沒有訓練模型。

## 結果與限制

按材料等權合併，HGB 與 Zhuo 的零能隙 MAE 分別為 0.3331、0.2387 eV，正值 MAE 為 0.5535、0.5768 eV。官方五折有 1,252 筆測試材料的元素集合也在同折訓練資料中。

## 消融與對照

N/A

## 硬體與計時

Colab CPU 成功執行約 42.6 秒，依 run_state.json 的開始與完成時間計算，不含首次解壓路徑錯誤。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_gap/src/prepare.py) · [實驗設定與出處](../../catalog/gap.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 12_oof_diagnostics -- --help
~~~

## 原始紀錄

- [matbench_expt_gap/reports/issue10_improvement.md](../../../matbench_expt_gap/reports/issue10_improvement.md)
- [matbench_expt_gap/runs/colab-issue10-improvement/run_state.json](../../../matbench_expt_gap/runs/colab-issue10-improvement/run_state.json)
- [matbench_expt_gap/runs/colab-issue10-improvement/result/checkpoint.json](../../../matbench_expt_gap/runs/colab-issue10-improvement/result/checkpoint.json)
- [matbench_expt_gap/runs/colab-issue10-improvement/result/splits.json](../../../matbench_expt_gap/runs/colab-issue10-improvement/result/splits.json)
- [matbench_expt_gap/runs/colab-issue10-improvement/result/magpie](../../../matbench_expt_gap/runs/colab-issue10-improvement/result/magpie)
- [matbench_expt_gap/runs/colab-issue10-improvement/result/oof_errors.csv](../../../matbench_expt_gap/runs/colab-issue10-improvement/result/oof_errors.csv)
- [matbench_expt_gap/src/verify.py](../../../matbench_expt_gap/src/verify.py)
- [matbench_expt_gap/uv.lock](../../../matbench_expt_gap/uv.lock)
