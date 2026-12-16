# 更換元素集合切分後，兩階段模型是否仍有優勢？（#12）

[實驗能隙](../README.md) · 1126 a6f001c2 · [HGB、RF、CatBoost、TabPFN 3.5](../../../matbench_expt_gap/src/robustness.py)

## 資料與設計

重用 4,604 筆、3,705 組元素集合及 Magpie 132 欄。切分種子 5913、5914、5915，每組外五折、內三折。模型種子固定 5910。

按正能隙分層並隔離元素集合。比較 HGB 直接回歸 A、兩階段 B、調整門檻 B′，以及 TabPFN 直接回歸 T 和兩階段 TB。先折內選模，再按折與切分等權平均。

## 結果與限制

分組 MAE（平均 ± 切分 SD，eV）為 A 0.440 ± 0.001、B 0.370 ± 0.006、B′ 0.361 ± 0.007、T 0.371 ± 0.001、TB 0.319 ± 0.003。B 與 T 平手。TB − T 為 −0.0514 eV（95% CI −0.0626 至 −0.0408）。僅評估切分穩健性，不能與官方榜單排名。

## 消融與對照

相對 B，換用機率加權、回歸器納入零值、移除分類器的 MAE 變化依序為 +0.0229、+0.0013、+0.6910 eV。納入零值的差異無法分辨。

## 硬體與計時

WSL2 四個 CPU worker 內／外折 1.1／2.6 分鐘。Colab Tesla T4 的 T 內／外折 108.7／17.2 分鐘，TB 內折兩批 92.5（含斷線）、85.5 分鐘，外折 21.9 分鐘。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_gap/src/robustness.py) · [實驗設定與出處](../../catalog/gap.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 05_tabpfn_robustness -- --help
~~~

## 原始紀錄

- [matbench_expt_gap/reports/robustness_tabpfn_protocol.md](../../../matbench_expt_gap/reports/robustness_tabpfn_protocol.md)
- [matbench_expt_gap/reports/issue12_results.md](../../../matbench_expt_gap/reports/issue12_results.md)
- [matbench_expt_gap/runs/robustness-splits/splits_robustness.json](../../../matbench_expt_gap/runs/robustness-splits/splits_robustness.json)
- [matbench_expt_gap/runs/robustness-sealed](../../../matbench_expt_gap/runs/robustness-sealed)
- [matbench_expt_gap/runs/robustness-summary/summary.json](../../../matbench_expt_gap/runs/robustness-summary/summary.json)
- [matbench_expt_gap/runs/robustness-summary/unit_metrics.csv](../../../matbench_expt_gap/runs/robustness-summary/unit_metrics.csv)
- [matbench_expt_gap/runs/robustness-summary/outer_predictions.csv.gz](../../../matbench_expt_gap/runs/robustness-summary/outer_predictions.csv.gz)
- [matbench_expt_gap/runs/robustness-summary/verification.json](../../../matbench_expt_gap/runs/robustness-summary/verification.json)
- [matbench_expt_gap/runs/robustness-summary/gpu_repro.json](../../../matbench_expt_gap/runs/robustness-summary/gpu_repro.json)
- [matbench_expt_gap/src/verify_robustness.py](../../../matbench_expt_gap/src/verify_robustness.py)
- [matbench_expt_gap/environments/tabpfn/uv.lock](../../../matbench_expt_gap/environments/tabpfn/uv.lock)
