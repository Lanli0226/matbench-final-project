# 資料卡

[Matbench v0.1](https://matbench.materialsproject.org/) 的四個任務由 matminer 提供原始壓縮資料。[官方中繼資料](../../matbench/matbench_v0.1_dataset_metadata.json)與[切分](../../matbench/matbench_v0.1_validation.json)保留原版。資料授權與引用應依各原始來源，程式授權見 [LICENSE](../../LICENSE)。

| 檔名前綴 | 一筆樣本 | 筆數 | 預測目標 |
|---|---|---:|---|
| matbench_expt_gap | 化學式 | 4,604 | 實驗能隙 eV |
| matbench_expt_is_metal | 化學式 | 4,921 | 實驗金屬性 |
| matbench_mp_gap | 晶體結構 | 106,113 | PBE 能隙 eV |
| matbench_mp_is_metal | 晶體結構 | 106,113 | PBE 金屬性 |

每一筆材料在官方五折中只進入外測一次。額外分組測試、內驗證與官方成績分開解讀。見[資料稽核](../reports/05-four-task-data.md)。

四份原始檔位於交付包 data/raw，名稱為上表前綴加 .json.gz。Git 工作區可從 matminer 的資料目錄取得相同檔案，用 [manifest.json](manifest.json) 核對壓縮檔位元組。特徵矩陣依各任務的 prepare 程式重建。[trent.json](trent.json) 記錄匯入檔案的 SHA-256，文字採 LF，已移除 nanoTabPFN 私有下載參數。
