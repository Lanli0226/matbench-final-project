# 直接回歸與兩階段能隙預測（#10）

[實驗能隙](../README.md) · 1126 a6f001c2 · [HGB、Random Forest、CatBoost](../../../matbench_expt_gap/src/experiment.py)

## 資料與設計

4,604 筆，132 欄 Magpie。元素集合互斥切分（5910）及官方切分各外五折、內三折，模型種子 5910、5911、5912。

內折以 MAE 選模，封存設定後才評外折。A 直接回歸，B 先估正能隙機率 p，再預測正值 r。30 組 B 都選 p ≥ 0.5 時輸出 r，否則輸出 0。

## 結果與限制

元素集合互斥時 A、B 的 MAE 為 0.441、0.364 eV，配對差 −0.077 eV（95% CI −0.093 至 −0.060）。官方五折為 0.4283、0.3566 eV。HGB 三個種子的預測相同，分折仍有變異。

## 消融與對照

相對分組測試的 B，改用 p × r、用全部列訓練回歸器、移除分類器的 MAE 分別增加 0.038、0.010、0.686 eV，第二項區間含零。使用真實類別可減少 0.163 eV，僅作診斷。

## 硬體與計時

WSL2，i7-14700K 四實體核心，內驗證 13.6 分鐘、外測 5.2 分鐘，合計 1,791 次擬合。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_gap/src/experiment.py) · [實驗設定與出處](../../catalog/gap.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 04_hurdle_regression -- --help
~~~

## 原始紀錄

- [matbench_expt_gap/reports/issue10_protocol.md](../../../matbench_expt_gap/reports/issue10_protocol.md)
- [matbench_expt_gap/reports/issue10_results.md](../../../matbench_expt_gap/reports/issue10_results.md)
- [matbench_expt_gap/runs/colab-issue10-improvement/result](../../../matbench_expt_gap/runs/colab-issue10-improvement/result)
- [matbench_expt_gap/runs/myLinux-real-20261205/run/summary.json](../../../matbench_expt_gap/runs/myLinux-real-20261205/run/summary.json)
- [matbench_expt_gap/runs/myLinux-real-20261205/run/fold_metrics.csv](../../../matbench_expt_gap/runs/myLinux-real-20261205/run/fold_metrics.csv)
- [matbench_expt_gap/runs/myLinux-real-20261205/run/outer_predictions.csv.gz](../../../matbench_expt_gap/runs/myLinux-real-20261205/run/outer_predictions.csv.gz)
- [matbench_expt_gap/runs/myLinux-real-20261205/run/verification.json](../../../matbench_expt_gap/runs/myLinux-real-20261205/run/verification.json)
- [matbench_expt_gap/runs/leaderboard-compare/leaderboard_compare.json](../../../matbench_expt_gap/runs/leaderboard-compare/leaderboard_compare.json)
- [matbench_expt_gap/src/verify_experiment.py](../../../matbench_expt_gap/src/verify_experiment.py)
- [matbench_expt_gap/environments/experiment/uv.lock](../../../matbench_expt_gap/environments/experiment/uv.lock)
