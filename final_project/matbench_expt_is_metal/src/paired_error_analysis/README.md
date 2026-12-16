# Issue #5：RF 與 TabPFN 配對錯誤分析

這份分析只讀既有的 out-of-fold 預測，不訓練模型。規格見 [`reports/paired_error_analysis_protocol.md`](../../reports/paired_error_analysis_protocol.md)，結果見 [`reports/paired_error_analysis.md`](../../reports/paired_error_analysis.md)。

需要的輸入（hash 不符時程式會停止）：

- `downloads/matbench/matbench_expt_is_metal.json.gz` 和 `matbench_expt_gap.json.gz`
- `runs/rf_magpie/official-fivefold/features.npz`
- `runs/grouped_classifier/splits.json`
- official 預測：`runs/classifier_comparison/colab-t4-20261126/{rf,tabpfn}/`
- grouped 預測：`runs/grouped_classifier/verified-180/grouped/{rf,tabpfn}/`。這個目錄被 `.gitignore` 排除；乾淨 checkout 需先依 issue #3 合併已追蹤的 checkpoint 重建：`python final_project/matbench_expt_is_metal/src/grouped_classifier/merge_checkpoints.py --output final_project/matbench_expt_is_metal/runs/grouped_classifier/verified-180 <colab-checkpoint-01 … colab-checkpoint-17>`（見 [grouped_classifier_comparison.md](../../reports/grouped_classifier_comparison.md)）。2026-12-05 已核對這 30 個 RF/TabPFN 預測檔與已追蹤 checkpoint 中的檔案 SHA256 逐一相同。

在 repo 根目錄執行，套件版本由 uv 固定：

```bash
uv run --system-certs --isolated --no-project --python 3.12 --with numpy==2.5.4 --with pandas==2.3.3 --with scikit-learn==1.9.1 --with pymatgen==2026.10.24 --with matplotlib==3.11.2 python -X utf8 final_project/matbench_expt_is_metal/src/paired_error_analysis/analyze.py --output <new-dir>
uv run --system-certs --isolated --no-project --python 3.12 --with numpy==2.5.4 --with pandas==2.3.3 --with scikit-learn==1.9.1 --with pymatgen==2026.10.24 --with matplotlib==3.11.2 python -X utf8 final_project/matbench_expt_is_metal/src/paired_error_analysis/verify.py --output <new-dir>
```

- `analyze.py` 重用 issue #3 的 `grouped_classifier/spec.py` 做輸入與切分驗證。它會輸出配對預測表、四象限、confusion、逐 fold 配對差、分層錯誤率、能隙 join audit、案例候選，以及 4 張圖和 `manifest.json`。
- `verify.py` 不 import 上述程式，直接從原始預測檔重算四象限、confusion 和 BA/AUC，並和 issue #3 的 `paired_folds.csv` 比對。
- 案例的文獻表 `case_literature.csv` 是人工整理，不由程式產生。
