# 從原始資料到實驗結果

所有指令從 final_project/ 執行。Python 3.12 與 uv 為共用環境。若只讀取結果，無須 GPU 或模型權重。

## 1. 檢查封存結果

~~~bash
uv sync --frozen
uv run --frozen python scripts/generate_report.py --check
uv run --frozen python scripts/verify_results.py
~~~

驗證器比對 trent 匯入清單、官方測試 ID、逐筆集成、逐折分數及 MP TabPFN 的預測雜湊與跨種子統計。用 `--write` 可重建兩份分折 CSV。更新 experiments/catalog 下的實驗規格後，用 `uv run --frozen python scripts/generate_report.py` 重建各任務頁與四張摘要表。

## 2. 重現實驗能隙基準

先依[資料卡](../data/README.md)準備四份壓縮檔。用新的輸出目錄保存每一次重跑。下列命令先依原標籤驗算四個任務，再建立實驗能隙特徵。

~~~bash
uv sync --frozen --extra classical
uv run --frozen --extra classical python verify_four_tasks.py --data data/raw --runs runs
uv run --frozen --extra classical python prepare_features.py data/raw/matbench_expt_gap.json.gz --output-dir work/magpie-replay
~~~

[首輪訓練指令](../README.md#reproduce-the-experimental-band-gap-baseline)從儲存庫根目錄執行。將歷史範例的 work/data 指向 data/raw，保留相同的資料雜湊。每次訓練前先核對官方折與內驗證規格，封存選模結果後才評外折。

## 3. 選擇其他實驗

~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 07_tabpfn_structure
uv run --frozen --all-extras python scripts/run_experiment.py --task matbench_expt_gap --experiment 09_regularization -- --help
~~~

只指定任務和實驗會印出該實驗頁面。`--` 之後的參數直接傳給原程式，路徑相對於啟動位置。各模型需要的輸入檔、硬體、切分和參數不同，請依頁面所連的原始 protocol 操作。

- [分類器比較](../matbench_expt_is_metal/reports/classifier_comparison_protocol.md)保留固定特徵、預算及種子。
- [能隙兩階段模型](../matbench_expt_gap/README.md)依序執行內折選模、封存與外測。
- [MP TabPFN](../experiments/issue19/README.md)先產生輸入，再依原 freeze 使用 Kaggle 雙 T4。權重存取需使用者自行授權。
- [nanoTabPFN](../reports/13-nano-tabpfn.md)需要上游 6071eec 與合成 prior。下載後對照[原始結果](../runs/neural-results/nano-tabpfn-expt_is_metal.json)的 prior_sha256。私有下載參數及權重未隨附。

## 4. 在原 Git 工作區建立交付包

~~~bash
uv run --frozen python scripts/package_project.py work/research.zip --data data/raw
~~~

須有兩個來源提交可供查核。輸出選用尚未存在的檔名。封裝包含四份通過雜湊的資料、官方切分、程式、環境、原始 runs 和報告。省略 --data 可只封裝實驗檔案。封裝後再從 ZIP 逐一讀回 run 檔核對大小與 SHA-256。
