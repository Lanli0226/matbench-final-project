# 第三輪試跑｜兩種模型已能從真實晶體學習並在中斷後接續

## Colab 怎麼跑？

上傳 [MP 能隙試跑筆記本](../colab_mp_gap_pilot.ipynb)，選 Python 3 與 T4 GPU，按「全部執行」並允許掛載 Google Drive。預設內建 2,048 筆真實資料，兩個模型各訓練三個 epochs。用輸出的兩份 metrics.json 比較每個 epoch 的內驗證 MAE、訓練秒數與 GPU 記憶體；計時欄位中的 train_seconds 排除驗證與寫檔，筆記本另印含 Drive 寫入的經過時間。峰值記憶體統計代表 PyTorch 配置給訓練張量的用量。

| 設定 | 資料與存放位置（Google Drive 的「我的雲端硬碟」之下） |
|---|---|
| FULL_FOLD = False（預設） | 1,843 筆訓練、205 筆內驗證。輸出於 matbench/round3/mp-gap-pilot2048。 |
| FULL_FOLD = True | 官方第零折可訓練的全體資料，再保留 10% 作內驗證。首次下載並驗證原始資料、建立週期晶體圖，後續可從 Drive 載入。輸出於 matbench/round3/mp-gap-fold0。 |

兩個模型分開存檔，每 20 個參數更新與每個 epoch 結束時寫入。每次先產生暫存檔，寫完再改名，保留最近兩份完整紀錄。權重、AdamW 狀態、當前 epoch、下一個批次、步數、驗證曲線與計時會一起保存。每個 epoch 的樣本順序與各步 dropout 種子可由已完成步數重建。

斷線後重新選 GPU、掛載同一個 Drive，以原本的 FULL_FOLD 設定執行全部。看到 Restored 與完成步數即為接續成功；已達三個 epochs 的模型會直接讀出成果。兩個 Colab 工作階段請各用不同輸出目錄。程式會檢查資料指紋、模型、批次大小、裝置類型與 PyTorch 版本。中斷發生在存檔之間時，會重做最近一段；首次完整折建圖中斷時會重新建圖。

## 本機驗證及動作紀錄

- 核對原始 Matbench 資料與官方切分 SHA-256。從第零折訓練 ID 以種子 5910 劃出內驗證集，再分別從兩邊抽出小規模試跑資料，確認沒有官方測試 ID。兩個模型讀取同一份輸入。小樣本涵蓋 60,341 個原子位置，建圖及資料準備共 8.94 秒。
- CGCNN 使用 8 Å 週期近鄰、每個原子最多 12 個鄰居、閘控卷積與平均池化。使用 LayerNorm，屬本組實作。化學組成 Transformer 使用元素 token、原子分率及其對數，兩層四頭自注意力。以簡立方晶體驗證跨晶胞影像，另檢查遮罩及元素順序不變性。完整折建圖發現 8 Å 內可有孤立原子，保留原子並遮罩其空鄰居。
- 兩模型以 batch 32、AdamW、學習率 0.001、單種子各跑三個 epochs。在 CPU 實際模擬第 20 個更新存檔後中斷，重啟後完成 174 步，兩模型所有最終權重均與各自連續訓練逐值相同。
- 保留 [Transformer CPU 指標](../runs/neural-pilot/transformer-cpu.json)、[CGCNN CPU 指標](../runs/neural-pilot/cgcnn-cpu.json)與[建圖紀錄](../runs/neural-pilot/preparation.json)。Colab T4 的裝置運算檢查已由使用者完成，Drive 實際寫入及 T4 訓練速度待使用者執行本筆記本量測。

| 小規模試跑驗證 MAE（eV） | epoch 1 | epoch 2 | epoch 3 |
|---|---:|---:|---:|
| 化學組成 Transformer | 0.9652 | 0.7811 | 0.7739 |
| CGCNN | 1.0033 | 0.8606 | 0.7996 |

兩者的內驗證誤差均下降，顯示訓練流程有更新到可用的參數。此處的單種子短跑用來驗證流程與量測資源。正式模型比較仍須完成規格中的選模、五折與跨種子評估。本階段由 Codex 實作、執行與整理紀錄，未使用子代理。

## 完整第零折的 CPU 計時

另外以完整訓練規模各跑一個 epoch。76,401 筆訓練、8,489 筆內驗證，合計涵蓋該外折的全部訓練 ID。2,544,914 個原子位置中有 2 個在 8 Å 內無近鄰，兩者均保留。建圖及資料準備共 72.88 秒。CPU 使用 2 個 PyTorch 執行緒。驗證 MAE 為單 epoch 的進度指標，T4 的整輪預算應依同機器實測另估。

| 模型 | 訓練秒數 | 驗證秒數 | 內驗證 MAE（eV） |
|---|---:|---:|---:|
| 化學組成 Transformer | 7.422 | 0.171 | 0.5352 |
| CGCNN | 69.606 | 3.617 | 0.5410 |

[建圖紀錄](../runs/neural-pilot/fold0-preparation.json) · [Transformer 指標](../runs/neural-pilot/fold0-transformer-cpu.json) · [CGCNN 指標](../runs/neural-pilot/fold0-cgcnn-cpu.json)

## Colab T4 小規模試跑驗收（2026-11-30）

使用者提供 Drive 匯出的 ZIP。已驗證壓縮檔完整性、輸入資料 SHA-256，以及兩個模型各自第 160、174 步續跑檔均可載入。以第 174 步權重在本機重新預測相同的 205 筆驗證資料，兩個 MAE 與 T4 紀錄的差都小於 0.000001 eV。這次確認了 Drive 產出的模型可讀；Colab 斷線重連的實際過程仍未觀測。

| 模型 | T4 第 3 epoch 內驗證 MAE | T4 第 2–3 epoch 平均訓練秒數 | 同資料 CPU 平均訓練秒數 | T4 訓練張量峰值 |
|---|---:|---:|---:|---:|
| Transformer | 0.7652 eV | 0.504 | 0.168 | 20.7 MiB |
| CGCNN | 0.7996 eV | 0.495 | 1.531 | 127.7 MiB |

**決策：進入完整第零折的三個 epochs 資源量測。** 小規模下 CGCNN 在 T4 的訓練約快 3.1 倍，Transformer 在本機 CPU 較快。下次保留筆記本最後一格列出的含 Drive 寫入總秒數，成本評估須納入建圖與存檔。完整折量測及多種子比較完成前，保留兩種模型。[Transformer T4 紀錄](../runs/neural-pilot/transformer-t4.json) · [CGCNN T4 紀錄](../runs/neural-pilot/cgcnn-t4.json)

## 2026-12-07｜啟動第零折正式選模

本機 CPU 已啟動 MP 能隙 Transformer 與 CGCNN。兩組共用 76,401 筆內訓練與 8,489 筆內驗證資料，啟動時核對材料 ID 及切分。各模型用種子 5910 試學習率 0.001、0.0003，batch 64，每次最多 80 epochs，內驗證 MAE 連續 10 個 epochs 未改善即早停。同分取較小學習率。選定後自動補跑種子 5911、5912。每 100 次更新與每個 epoch 保留續跑檔。

以含 PyTorch 與 NumPy 的 Python 環境執行下列指令。兩模型各以自己的 `--model` 參數執行，可寫入同一結果目錄。

```bash
python final_project/train_mp_gap_fold0.py final_project/work/neural-pilot/fold0.npz \
  final_project/work/neural-training/mp-gap-fold0-20261207-132807 --model transformer
```

本次輸出保存在本機 `work/neural-training/mp-gap-fold0-20261207-132807`。已啟動的是第零折內驗證選模。完整 T4 資源量測、正式五折與測試集評分仍待完成。

## 2026-12-07｜跨電腦續跑

14:19（台北時間）的 [檢查點清單](../runs/neural-checkpoints/2026-12-07/receipt.json)保存本機第 0 折的進度及 SHA-256。Transformer 已比較兩個學習率，選出 0.0003，種子 5911 已完成 74 個 epochs。CGCNN 正以 0.001 跑種子 5910，已完成 25 個 epochs。Colab T4 的 2,048 筆試跑已重新核對，兩模型各完成 3 個 epochs，驗證 MAE 與 11 月 30 日紀錄一致。

### 另兩台電腦各接一折

從 repo 根目錄操作。保留本機上的第 0 折，由其他兩台分別跑第 1、2 折。以下以第 1 折為例，第 2 折將檔名、輸出目錄及兩個 `--fold 1` 改成第 2 折。每個模型會自行比較兩個學習率並補跑其餘兩個種子。第 3、4 折也用同一入口。

使用 Python 3.11。訓練環境含 `torch==2.14.1` 與 `numpy==2.4.4`。建圖另需 `ijson==3.6.0`、`pymatgen==2026.10.24`，本機建圖環境使用 `numpy==2.4.6`。已有可用 CUDA 環境的機器可將訓練指令改為 `--device cuda`，並保存各折的實際裝置與版本。正式交付的完整環境鎖檔仍待建立。

```bash
python -c "from pathlib import Path; Path('final_project/work/data').mkdir(parents=True, exist_ok=True)"
curl -fL https://ml.materialsproject.org/projects/matbench_mp_gap.json.gz -o final_project/work/data/matbench_mp_gap.json.gz
python final_project/prepare_neural_pilot.py final_project/work/data/matbench_mp_gap.json.gz final_project/work/neural-pilot/fold1.npz --fold 1
python -u final_project/train_mp_gap_fold0.py final_project/work/neural-pilot/fold1.npz final_project/work/neural-training/mp-gap-fold1 --fold 1 --model transformer --device cpu
python -u final_project/train_mp_gap_fold0.py final_project/work/neural-pilot/fold1.npz final_project/work/neural-training/mp-gap-fold1 --fold 1 --model cgcnn --device cpu
```

各工作輸出 `metrics.json`、最佳權重、續跑檔及模型的 `selection.json`。兩個模型可共用同一折的資料檔；每個「折＋模型」只由一台電腦寫入。跑完請保留該折的整個輸出目錄。

### 接手第 0 折

若由另一台接手第 0 折，使用檢查點資料夾內的原始 `fold0.npz`。續跑檔會核對資料檔的 SHA-256、裝置類型與 PyTorch 版本。這份快照使用 CPU、PyTorch 2.14.1。不同 CPU 的結果可能有數值差異。若改用 GPU，請分配尚未開跑的折。

```bash
python -m zipfile -e final_project/runs/neural-checkpoints/2026-12-07/fold0-checkpoints.zip final_project/work/neural-training/mp-gap-fold0-resume
python -u final_project/train_mp_gap_fold0.py final_project/runs/neural-checkpoints/2026-12-07/fold0.npz final_project/work/neural-training/mp-gap-fold0-resume --fold 0 --model transformer --device cpu
python -u final_project/train_mp_gap_fold0.py final_project/runs/neural-checkpoints/2026-12-07/fold0.npz final_project/work/neural-training/mp-gap-fold0-resume --fold 0 --model cgcnn --device cpu
```

這是當時點的快照。本機持續訓練，因此接手前先取最新快照或確認接受重跑快照之後的步數。五折測試預測仍待各折選模與權重封存後統一產生。

## 2026-12-08｜第 0 折最佳權重交付

本機第 0 折已於 12 月 7 日 20:24（台北時間）完成選模與三種子訓練。[交付清單](../runs/mp-gap-neural/fold_0/manifest.json)列出六份最佳權重、各種子的驗證指標與檔案 SHA-256，並附兩個模型的完整選模紀錄和資料來源雜湊。交付前已用保存的權重重算同一批 8,489 筆內驗證資料。

| 模型 | 選定學習率 | 內驗證 MAE（eV，三種子平均 ± 樣本標準差） |
|---|---:|---:|
| Transformer | 0.0003 | 0.3543 ± 0.0019 |
| CGCNN | 0.001 | 0.2820 ± 0.0176 |

此處只涵蓋第 0 折的內驗證結果。其餘折的結果尚未驗收，官方五折測試尚未評分。
