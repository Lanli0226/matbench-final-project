# 分別移除分類與回歸分支的價電子特徵（#15）

[實驗能隙](../README.md) · 1126 a6f001c2 · [TabPFN 3.5 hurdle](../../../matbench_expt_gap/src/valence_ablation.py)

## 資料與設計

沿用 #12 的 4,604 筆、三組元素集合互斥五折（5913、5914、5915）及封存參數，模型種子 5910。

固定門檻 0.5。分類器 p 用全部訓練列，回歸器 r 用正值列。一次只從一個分支刪去 C 組 30 欄，保留 102 欄。

## 結果與限制

完整模型、移除 p 分支 C 組、移除 r 分支 C 組的端到端 MAE 依序為 0.3193、0.3214、0.3184 eV。相對完整模型的兩組差值區間都含零。

## 消融與對照

移除 p 分支 C 組的 Brier 差為 −0.0005（95% CI −0.0014 至 +0.0005）。移除 r 分支 C 組的正值 MAE 差為 −0.0012 eV（−0.0057 至 +0.0031）。兩者均落在預先設定的等效範圍。

## 硬體與計時

Tesla T4 共 30 次工作，首筆開始至末筆完成 19.2 分鐘。p、r 分支擬合與預測分別累計 11.7、5.9 分鐘。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../matbench_expt_gap/src/valence_ablation.py) · [實驗設定與出處](../../catalog/gap.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_gap --experiment 07_valence_ablation -- --help
~~~

## 原始紀錄

- [matbench_expt_gap/reports/issue15_valence_protocol.md](../../../matbench_expt_gap/reports/issue15_valence_protocol.md)
- [matbench_expt_gap/reports/issue15_valence_results.md](../../../matbench_expt_gap/reports/issue15_valence_results.md)
- [matbench_expt_gap/runs/tb-valence-preregistered/manifest.json](../../../matbench_expt_gap/runs/tb-valence-preregistered/manifest.json)
- [matbench_expt_gap/runs/tb-valence-preregistered/columns.csv](../../../matbench_expt_gap/runs/tb-valence-preregistered/columns.csv)
- [matbench_expt_gap/runs/tb-valence-ablation/fold_metrics.csv](../../../matbench_expt_gap/runs/tb-valence-ablation/fold_metrics.csv)
- [matbench_expt_gap/runs/tb-valence-ablation/paired_fold_deltas.csv](../../../matbench_expt_gap/runs/tb-valence-ablation/paired_fold_deltas.csv)
- [matbench_expt_gap/runs/tb-valence-ablation/predictions.csv.gz](../../../matbench_expt_gap/runs/tb-valence-ablation/predictions.csv.gz)
- [matbench_expt_gap/runs/tb-valence-ablation/verification.json](../../../matbench_expt_gap/runs/tb-valence-ablation/verification.json)
- [matbench_expt_gap/src/verify_valence.py](../../../matbench_expt_gap/src/verify_valence.py)
- [matbench_expt_gap/environments/tabpfn/uv.lock](../../../matbench_expt_gap/environments/tabpfn/uv.lock)
