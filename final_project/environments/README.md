# 執行環境

使用 Python 3.12。從 final_project 執行 uv sync --frozen，並按需求增加 --extra classical、--extra neural、--extra foundation 或 --all-extras。後續 uv run 使用相同的選項。共用鎖檔供這次整合使用，歷史依賴與 GPU 版本以原始紀錄為準。

| 用途 | 原始環境 |
|---|---|
| 四任務與 Zhuo | [訓練版本](../requirements-training.txt) · [試算表讀取](../requirements-zhuo.txt) |
| 實驗能隙 | [特徵](../matbench_expt_gap/uv.lock) · [比較](../matbench_expt_gap/environments/experiment/uv.lock) · [GPU](../matbench_expt_gap/environments/tabpfn/uv.lock) |
| 實驗金屬性 | [RF](../matbench_expt_is_metal/uv.lock) · [分類比較](../matbench_expt_is_metal/environments/classifier_comparison/uv.lock) |
| MP TabPFN | [Kaggle 原始套件](../runs/issue19/official-v4/pip-freeze.txt) |

CUDA、Kaggle Secrets、授權權重及 nanoTabPFN 上游資料需依實驗另備。共用環境不保證跨裝置逐位元相同。
