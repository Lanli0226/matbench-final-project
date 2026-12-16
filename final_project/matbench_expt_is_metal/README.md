# matbench_expt_is_metal

固定四分類器的 Colab 實驗：[notebook](analyses/classifier_comparison_colab.ipynb) · [事前規格與限制](reports/classifier_comparison_protocol.md)。使用原有資料與 132 欄 Magpie，環境位於 `environments/classifier_comparison/`，不影響既有 RF 環境。新實驗分支為 `experiment/expt-metal-classifiers-colab-20261126`。

[Colab 固定分類器比較報告、驗證與限制](reports/classifier_comparison_colab.md)。

四模型共 60 折已完成並獨立驗算；TabPFN 平均 BA 0.924180，RF 0.914490。[Executed notebook（含獨立本機後驗證）](analyses/classifier_comparison_colab.executed.ipynb) · [逐折預測與來源](runs/classifier_comparison/colab-t4-20261126/)。

私人 repo 需先於 repo 根目錄準備最小來源包，再在 Colab 第一個 code cell 上傳；輸出路徑必須尚未存在：

```powershell
uv run --no-project --python 3.12 python final_project/matbench_expt_is_metal/src/classifier_comparison/prepare_sources.py --output metal-comparison-source.zip
```

本目錄集中管理此任務的分析與實驗成果，由目前的 `trent` 分支管理。原始分析來自 `analysis/matbench_expt_is_metal` 分支；原 worktree 保存在 `../.worktrees/matbench_expt_is_metal/`，其未提交內容亦保留。

| 目錄 | 內容 |
|---|---|
| `analyses/` | notebook、figures 圖表與 tables CSV |
| `reports/` | EDA 摘要、研究與重現報告 |
| `runs/` | 品質檢查、模型預測、指標與原始執行快照 |

- [分析 notebook](analyses/analysis.ipynb)
- [簡短分析](reports/eda_summary.md)

資料從 repository 的 `downloads/matbench/matbench_expt_is_metal.json.gz` 讀取。EDA 可使用 repository 根目錄既有 `.venv`。搬移保留原始計算結果；原 notebook 與摘要另存於 `runs/eda/provenance/`。完整來源／目的地與雜湊對照見 [搬移紀錄](../task-folder-migration.json)。

新電腦尚未有資料時，可從本任務目錄下載同一份官方檔案；訓練與驗算程式會再核對固定 SHA256：

```powershell
$dataPath = '../../downloads/matbench/matbench_expt_is_metal.json.gz'
if (-not (Test-Path -LiteralPath $dataPath)) {
    New-Item -ItemType Directory -Path '../../downloads/matbench' -Force | Out-Null
    Invoke-WebRequest -Uri 'https://ml.materialsproject.org/projects/matbench_expt_is_metal.json.gz' -OutFile $dataPath
}
```

## RF/Magpie 方法重現

- [完整報告](reports/rf_magpie-official-fivefold.md)
- [事前規格](reports/rf_magpie_protocol.md)（保留原始實驗時的分支與路徑描述）
- [保存結果](runs/rf_magpie/official-fivefold/)
- [來源快照](sources/rf_magpie/)

從本任務目錄執行：

```powershell
uv sync --frozen --python 3.12
uv run --frozen python src/rf_magpie/test_run.py
uv run --frozen python src/rf_magpie/verify.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_magpie/official-fivefold
```

從頭訓練時使用新的輸出目錄，避免覆蓋歷史證據：

```powershell
uv run --frozen python src/rf_magpie/run.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_magpie/replay-01
uv run --frozen python src/rf_magpie/verify.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_magpie/replay-01
uv run --frozen python src/rf_magpie/report.py --output runs/rf_magpie/replay-01
```

本次既有 run 的原始訓練程式、protocol 與鎖檔位於 `runs/rf_magpie/official-fivefold/provenance/`。既有環境及 source hashes 保留原值，驗證時核對這些原始快照。更新後的訓練程式會為新 run 保存同樣的快照。原虛擬環境留在歷史 worktree；此目錄的環境由 uv 依鎖檔重新建立。

## 單變因物理假說消融（2026-11-26）

只使用原 4,921 筆與原 132 欄，對既有「電負度差」加入非遞增的金屬機率約束。兩組同樣使用原 RF 參數、官方五折、三個種子與門檻，共完成 30 次配對訓練。BA 由 0.914490 變為 0.913475，差 −0.101 個百分點；依事前固定的誤差規則視為平手，沒有改善證據。

- [物理假說、配對結果與限制](reports/rf_monotonic_ablation.md)
- [事前固定規格](reports/rf_monotonic_protocol.md)
- [逐筆 A/B 預測與驗算](runs/rf_monotonic/official-fivefold/)

以下使用相同 uv.lock；輸出指定新目錄，不覆蓋本次結果：

```powershell
uv run --frozen python src/rf_magpie/test_ablation.py
uv run --frozen python src/rf_magpie/ablate_monotonic.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_monotonic/replay-01
uv run --frozen python src/rf_magpie/verify_ablation.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_monotonic/replay-01
uv run --frozen python src/rf_magpie/report_ablation.py --output runs/rf_monotonic/replay-01
```

重跑會重新訓練 A/B 各 15 次。報告對每個新 run 使用獨立檔名；這輪不因測試分數再選限制方向、特徵或門檻。

## e-means 分群表示試驗（2026-11-26）

只用原資料，在每個訓練折 fit scaler 與 16 個 e-means 中心，再附加到中心的 16 欄平方距離給同一 RF。兩組每次分裂的候選欄位數均固定 11。原 RF 的 BA 為 0.914490，加入距離後為 0.911710；差 −0.278 個百分點，落在事前定義的折間波動內，沒有改善證據。

此方法是分群，不直接提供金屬分類。測試的是官方 Faiss CPU 1.16.0 發布版，與當時最新 main 有差異；沒有驗證作者的大規模加速主張，也沒有 k-means 對照。

- [分類效益、配對結果與限制](reports/e_means_classification.md)
- [事前規格](reports/e_means_protocol.md)
- [分群中心、scaler、預測與驗算](runs/rf_e_means/official-fivefold/)

Faiss 為選用依賴，使用同一份 uv.lock，指令須帶 `--extra e-means`。新 run 使用新輸出目錄：

```powershell
uv run --frozen --extra e-means python src/rf_magpie/test_e_means.py
uv run --frozen --extra e-means python src/rf_magpie/ablate_e_means.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_e_means/replay-01
uv run --frozen --extra e-means python src/rf_magpie/verify_e_means.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_e_means/replay-01
uv run --frozen --extra e-means python src/rf_magpie/report_e_means.py --output runs/rf_e_means/replay-01
```

## 五階段優化計畫（2026-11-26）

五個階段獨立對照原 RF：內層 OOF 選門檻、葉節點最少5筆、每次32個候選特徵、訓練內相關性去冗餘、同共同參數的 ExtraTrees。不依外層測試結果串接設定，原資料與標籤不變。

- [事前固定的五階段計畫](reports/rf_optimization_plan.md)
- [五階段總報告](reports/rf_optimization_summary.md)
- 個別報告：[1 門檻](reports/rf_optimization_stage_01.md)、[2 葉節點](reports/rf_optimization_stage_02.md)、[3 候選特徵](reports/rf_optimization_stage_03.md)、[4 去冗餘](reports/rf_optimization_stage_04.md)、[5 ExtraTrees](reports/rf_optimization_stage_05.md)
- [逐筆預測、內層OOF、保留欄位及驗算](runs/rf_optimization/official-fivefold/)

本輪新增105次擬合，原基準15次擬合的已驗證預測重用。從本任務目錄重跑時，指定新的輸出目錄：

```powershell
uv run --frozen python src/rf_magpie/test_optimize_five.py
uv run --frozen python src/rf_magpie/optimize_five.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_optimization/replay-01
uv run --frozen python src/rf_magpie/verify_five.py --data ../../downloads/matbench/matbench_expt_is_metal.json.gz --output runs/rf_optimization/replay-01
uv run --frozen python src/rf_magpie/report_five.py --output runs/rf_optimization/replay-01
```

`verify_five.py` 與 `report_five.py` 可用 `--stage 1` 至 `--stage 5` 只檢查或輸出已完成階段。全部階段完成後才產生總報告；各新 run 的報告使用獨立檔名，不覆蓋目前證據。
