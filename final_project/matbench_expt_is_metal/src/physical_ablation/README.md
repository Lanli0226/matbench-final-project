# 執行與驗算

在 repo 根目錄，確保原始 gzip、既有 132 欄特徵及 issue #3 切分存在。使用 `environments/classifier_comparison/uv.lock` 和 Python 3.12。事前先提交 protocol、特徵對照與程式，再進行任何外測。

```bash
uv sync --frozen --project final_project/matbench_expt_is_metal/environments/classifier_comparison --python 3.12
uv run --frozen --project final_project/matbench_expt_is_metal/environments/classifier_comparison python final_project/matbench_expt_is_metal/src/physical_ablation/train.py --output <new-run-directory> --deadline <unix-utc-deadline>
uv run --frozen --project final_project/matbench_expt_is_metal/environments/classifier_comparison python final_project/matbench_expt_is_metal/src/physical_ablation/verify.py --output <new-run-directory>
```

## 分片並行（Colab）

360 折拆成 7 個互斥分片，可同時在不同 runtime 執行：

| `--shard` | 硬體 | 外折數 |
|---|---|---:|
| `rf` | CPU | 180 |
| `tabpfn-official-5910`／`5911`／`5912` | T4 各一 | 各 30 |
| `tabpfn-grouped-5910`／`5911`／`5912` | T4 各一 | 各 30 |

`train.py --shard <name> --list --output <dir>` 只列出排程，不訓練。也可用 `--protocol`、`--model`、`--group`、`--seed` 自訂篩選，但不能與 `--shard` 混用。

1. 本機產生來源包（不含憑證）：`python final_project/matbench_expt_is_metal/src/physical_ablation/prepare_colab.py issue4-source.zip`
2. 每個 runtime 開 [`analyses/physical_ablation_colab.ipynb`](../../analyses/physical_ablation_colab.ipynb)，只改第一格的 `SHARD`，上傳同一份來源包。TabPFN 分片從 Colab Secret `TABPFN_TOKEN` 讀取憑證；`rf` 不需要 GPU 與 token。
3. Notebook 先掛載 Drive，執行中每 10 分鐘把已完成折打包到 `MyDrive/matbench-issue4/<SHARD>/<SHARD>-latest.zip`，寫入後讀回比對 SHA256；結束時再備份一次並下載。中斷後同一 runtime 重跑第二格會跳過已完成折。
4. 本機合併並驗算：

```bash
python final_project/matbench_expt_is_metal/src/physical_ablation/merge.py --output <merged-dir> <shard-zip> ...
python final_project/matbench_expt_is_metal/src/physical_ablation/verify.py --output <merged-dir>
```

`merge.py` 要求各分片的 manifest 除 `platform` 外完全一致（同程式、輸入、套件版本），只收 exit 0 且預測 hash 相符的折。完全相同的重複折只收一次，內容不同則拒絕；各折來源 ZIP 的 SHA256 與平台記在 `session_provenance.json`。`verify.py` 不加 `--partial` 時要求 360 折齊全。

### 單一 T4 跑完 TabPFN 180 折

[`analyses/physical_ablation_tabpfn_colab.ipynb`](../../analyses/physical_ablation_tabpfn_colab.ipynb) 在一個 T4 runtime 內以 `--model tabpfn` 跑全部 TabPFN 折：第一格上傳來源包並讀 Secret，第二格先試載權重確認 token，再掛 Drive、每 10 分鐘備份到 `MyDrive/matbench-issue4/tabpfn-all/`，第三格下載 ZIP。實測約 2 小時（每折平均 24 s）。

### 作圖

```bash
python final_project/matbench_expt_is_metal/src/physical_ablation/figure.py --output <merged-dir>
```

從 `table2.csv` 畫相對 Full A 的配對 ΔBA（pp，seed SD 與 fold SD），輸出 `delta_ba.png`。結果與 Table 2 見 [`reports/physical_feature_ablation.md`](../../reports/physical_feature_ablation.md)。
