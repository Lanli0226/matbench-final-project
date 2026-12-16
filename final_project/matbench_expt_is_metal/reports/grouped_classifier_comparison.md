# Issue #3 元素集合互斥與公平基準

[事前規格](grouped_classifier_protocol.md) · [重跑 notebook](../analyses/grouped_classifier_colab.ipynb) · [固定切分](../runs/grouped_classifier/splits.json)

已固定 4,921 筆、132 欄及 3,894 個元素集合。每種切分的外層與內層均通過覆蓋、ID 互斥與雙類別檢查。分組切分額外通過元素集合互斥檢查。

| 分組折 | 訓練筆數 | 測試筆數 | 訓練元素集合 | 測試元素集合 | 測試金屬數 |
|---|---:|---:|---:|---:|---:|
| 0 | 3,936 | 985 | 3,112 | 782 | 491 |
| 1 | 3,937 | 984 | 3,119 | 775 | 490 |
| 2 | 3,937 | 984 | 3,116 | 778 | 490 |
| 3 | 3,938 | 983 | 3,115 | 779 | 490 |
| 4 | 3,936 | 985 | 3,114 | 780 | 490 |

原始化學式字串無完全重複。元素集合可包含多種配比，所有原始列皆保留。完整 verifier 另輸出每個內外層切分的樣本、類別比例與元素集合數。

以 pymatgen 2026.10.24 重新解析全部 4,921 個原始化學式，所得元素集合與固定清單逐筆一致。官方切分有 **1,450/4,921（29.47%）** 筆測試材料的元素集合已在該折訓練集出現，分組切分為 **0/4,921**。兩種切分都各有 1 筆測試材料含有該折訓練集未見的個別元素。

將元素原子分率四捨五入到小數第 12 位作為診斷鍵後，有 4 組共 8 筆共享組成，其中 1 組標籤衝突。官方切分的 8 筆均有相同分率組成在該折訓練集，分組切分則為 0。分率鍵只用於核對，不改寫訓練特徵、切分或原標籤。詳見[逐折化學組成證據](../runs/grouped_classifier/composition_audit.json)。

## 結果（180/180 外折已驗算）

2026-11-30：12 個模型×切分組合各 15 折（5 折 × 3 個模型種子）全部通過嚴格 verifier。[自動產生的完整表](../runs/grouped_classifier/verified-180/report.md) · [逐折資料](../runs/grouped_classifier/verified-180/verified_folds.csv) · [配對逐折](../runs/grouped_classifier/verified-180/paired_folds.csv) · [成本](../runs/grouped_classifier/verified-180/costs.csv) · [各時段來源](../runs/grouped_classifier/verified-180/session_provenance.json)。

**觀察到的結果：** 元素集合互斥切分下，TabPFN 的平均測試 BA 仍高於 RF、CatBoost 及兩個調參版本。各折的領先幅度差異很大，且有折出現反向。分組切分下，TabPFN 與 TabICL 的差距（+0.231 pp）小於折間 SD（0.335），分組切分下不區分兩者高下。官方切分的差距為 +0.264 pp，大於種子 SD（0.200）與折間 SD（0.125），五折平均差皆為正。

![180 折的 BA 與 AUC](../runs/grouped_classifier/verified-180/comparison.png)

### Table 1

測試與內驗證分數為先平均五折、再對三個模型種子取平均；± 是三個種子平均值的樣本 SD。最後一欄是五折（各折先跨種子平均）的樣本 SD。

| 切分 | 模型 | 內驗證 BA | 測試 BA | 測試 AUC | Brier | 測試 BA 折間 SD |
|---|---|---:|---:|---:|---:|---:|
| 官方 | RF | 0.906902 ± 0.000445 | 0.914490 ± 0.000769 | 0.972574 ± 0.000138 | 0.065027 ± 0.000120 | 0.007294 |
| 官方 | RF 調參 | 0.907885 ± 0.000191 | 0.914354 ± 0.000469 | 0.972172 ± 0.000288 | 0.065211 ± 0.000287 | 0.008002 |
| 官方 | CatBoost | 0.908181 ± 0.000691 | 0.912996 ± 0.000200 | 0.971826 ± 0.000398 | 0.063644 ± 0.000467 | 0.004293 |
| 官方 | CatBoost 調參 | 0.910978 ± 0.000404 | 0.914622 ± 0.000611 | 0.972407 ± 0.000516 | 0.063901 ± 0.000822 | 0.005249 |
| 官方 | TabICL | 0.912094 ± 0.000599 | 0.921544 ± 0.001738 | 0.976502 ± 0.000368 | 0.058089 ± 0.000520 | 0.007603 |
| 官方 | TabPFN | 0.915830 ± 0.000472 | 0.924180 ± 0.000402 | 0.978369 ± 0.000334 | 0.055424 ± 0.000333 | 0.007463 |
| 分組 | RF | 0.904042 ± 0.000823 | 0.907992 ± 0.000824 | 0.968539 ± 0.000044 | 0.069245 ± 0.000057 | 0.008217 |
| 分組 | RF 調參 | 0.905972 ± 0.000635 | 0.908940 ± 0.000610 | 0.968207 ± 0.000370 | 0.069221 ± 0.000251 | 0.006392 |
| 分組 | CatBoost | 0.907894 ± 0.000339 | 0.908049 ± 0.001244 | 0.968106 ± 0.000261 | 0.067730 ± 0.000468 | 0.006823 |
| 分組 | CatBoost 調參 | 0.910401 ± 0.000319 | 0.909740 ± 0.000707 | 0.968744 ± 0.000106 | 0.068375 ± 0.000075 | 0.006141 |
| 分組 | TabICL | 0.907100 ± 0.001098 | 0.917888 ± 0.000607 | 0.972185 ± 0.000618 | 0.061876 ± 0.000990 | 0.009282 |
| 分組 | TabPFN | 0.910244 ± 0.000562 | 0.920201 ± 0.000656 | 0.973787 ± 0.000425 | 0.059915 ± 0.000344 | 0.010482 |

分組切分的內驗證中，調參 CatBoost（0.910401）略高於 TabPFN（0.910244），TabICL（0.907100）低於調參 CatBoost。外測的模型排序和內驗證排序不同，不能依外測結果回頭挑選模型後當作盲測成績。

各模型由官方改為分組切分，平均測試 BA 都下降：RF −0.650、RF 調參 −0.541、CatBoost −0.495、CatBoost 調參 −0.488、TabPFN −0.398、TabICL −0.366 個百分點。兩種切分的測試折組成不同，這是描述性比較。

### TabPFN 的同種子、同折配對差（ΔBA，百分點）

| 切分 | 對照 | 平均 ΔBA | 種子 SD | 折間 SD | 15 對中 TabPFN 較高 | 五折平均差範圍 |
|---|---|---:|---:|---:|---:|---:|
| 官方 | RF | +0.969 | 0.052 | 0.226 | 15 | +0.779 至 +1.353 |
| 官方 | RF 調參 | +0.983 | 0.024 | 0.270 | 15 | +0.677 至 +1.353 |
| 官方 | CatBoost 調參 | +0.956 | 0.101 | 0.703 | 14 | +0.270 至 +2.140 |
| 官方 | TabICL | +0.264 | 0.200 | 0.125 | 10 | +0.100 至 +0.404 |
| 分組 | RF | +1.221 | 0.061 | 1.077 | 13 | −0.368 至 +2.271 |
| 分組 | RF 調參 | +1.126 | 0.083 | 1.000 | 13 | −0.436 至 +2.062 |
| 分組 | CatBoost 調參 | +1.046 | 0.112 | 0.694 | 14 | +0.173 至 +2.001 |
| 分組 | TabICL | +0.231 | 0.042 | 0.335 | 10 | −0.099 至 +0.747 |

種子 SD 只描述模型亂數造成的變化，所有種子共用同一組切分。換一批測試材料的敏感度要看折間 SD。15 對結果共享資料與折，並非獨立樣本；本報告沒有做顯著性或等效性檢定。分組切分的平均領先大於官方切分，但折間 SD 也大得多，不能據此說 TabPFN 在未見元素集合上的優勢變大。

### 限制

- 分組切分只隔離元素集合。單一元素仍會以其他組合出現在訓練集，不代表對全新元素的外推。
- 輸入只有化學組成，無法區分晶相與實驗條件。
- 官方切分的資料與外測結果在本次實驗前已被查看，屬探索性評估。
- RF 與 CatBoost 各有 12 組候選；TabPFN 與 TabICL 使用固定設定與預訓練權重。預訓練成本未計入。TabICL 的 132 欄超過其報告列出的預訓練欄數。
- 結果跨多個 Colab 時段與 CPU／GPU 硬體，耗時不可直接當作同一硬體的速度比較。官方固定模型的外測預測與耗時沿用歷史紀錄。

AI 使用：Codex 協助程式、實驗操作與報告；Claude 協助部分 Colab 操作與備份、最後一批 grouped TabPFN 的查核、匯入與合併驗算，以及本節與投影片更新。指標由 verifier 以逐筆預測重算。自動產生的 `verified-180/report.md` 結尾只列 Codex，以本段為準。

## 乾淨環境重現

2026-11-30 在本機以 `uv run --isolated --no-project --python 3.12` 建立全新環境，套件版本與 `classifier_comparison/uv.lock` 相同（numpy 2.5.4、pandas 2.3.3、scikit-learn 1.9.1、matplotlib 3.11.2）。[紀錄](../runs/grouped_classifier/clean-replay-20261130/replay.json)

- **Verifier：** 對合併 checkpoint 01–17 的結果重新驗算，得到 180/180 外折、12/12 組合；`table1.csv`、`paired_summary.csv`、`verified_folds.csv`、`paired_folds.csv` 與已提交版本逐位元組相同。
- **訓練器：** 重跑 grouped RF seed 5910 fold 0（含三個內驗證折）。985 筆的 ID 與順序相同，機率最大絕對差為 0，BA、AUC、Brier 與三個內驗證 BA 皆完全相同。預測檔的 gzip 容器位元組不同，所以檔案 SHA256 不同，解壓後內容一致。
- **未重跑：** 其餘 179 個外折未重新訓練，由 verifier 從逐筆預測重算全部指標。CatBoost、TabICL、TabPFN 未在本機重訓；TabICL／TabPFN 需要 CUDA，TabPFN 另需授權 token。Colab notebook 未在新 runtime 從頭完整執行。

## 驗收對照

| Issue #3 驗收項目 | 狀態 | 證據 |
|---|---|---|
| 開跑前提交規格、搜尋空間、seeds、切分與雜湊、鎖檔、權重雜湊、停止規則 | 完成 | [事前規格](grouped_classifier_protocol.md)、`fddb512`；故障修正逐次記錄於下方執行進度 |
| 資料、官方切分、grouped 覆蓋與 ID／group 互斥、內層檢查 | 完成 | 本報告開頭的切分表、[split_audit.csv](../runs/grouped_classifier/verified-180/split_audit.csv)、[composition_audit.json](../runs/grouped_classifier/composition_audit.json) |
| 兩種切分 × 6 模型 × 3 seeds × 5 folds＝180 外折；tuned 保存 12×3 內驗證候選；固定模型保存內驗證分數 | 完成 | [verified_folds.csv](../runs/grouped_classifier/verified-180/verified_folds.csv)；各 checkpoint 的 `candidate_*.json` |
| 逐折保存 ID、標籤、機率、hard、設定與耗時；獨立 verifier 重算 | 完成 | verifier 不匯入訓練器，容差 1e-12；乾淨環境重跑結果相同 |
| ddof=1；seed SD 與 fold SD；對 RF、RF 調參、CatBoost 調參的同 seed／fold 配對差（BA pp、AUC 附 SD） | 完成 | [table1.csv](../runs/grouped_classifier/verified-180/table1.csv)、[paired_summary.csv](../runs/grouped_classifier/verified-180/paired_summary.csv) |
| Table 1 欄位與 official→grouped 描述性變化 | 完成 | 上方 Table 1、[自動報告](../runs/grouped_classifier/verified-180/report.md)（含內驗證 AUC 與 ΔAUC） |
| 圖：BA/AUC error bars、逐折配對差、計算成本 | 完成 | [comparison.png](../runs/grouped_classifier/verified-180/comparison.png)、[paired.png](../runs/grouped_classifier/verified-180/paired.png)、[costs.png](../runs/grouped_classifier/verified-180/costs.png)，皆為自製 |
| 如實回答、不宣稱顯著或等效、grouped 範圍與探索性限制 | 完成 | 「結果」與「限制」兩節 |
| 可重跑的 notebook／script、鎖檔、manifest、事件紀錄、原始預測、驗算報告、限制與 AI 揭露；完整 verifier 與乾淨環境 smoke replay | 完成（部分重跑） | 「重跑」與本節；未重跑項目列於上方 |

## 重跑

在 repo 根目錄使用 Python 3.12。原始 `matbench_expt_is_metal.json.gz` 路徑沿用任務 README。組包程式不需要讀取 .env。

```powershell
uv run --no-project --python 3.12 --with numpy==2.5.4 --with scikit-learn==1.9.1 python final_project/matbench_expt_is_metal/src/grouped_classifier/prepare_colab.py issue3-source.zip
```

用 ego-browser 在 Colab 開啟 notebook，選專用 T4，第一格上傳上面的來源包。隔離環境使用上一輪的鎖檔，TabPFN 從 Colab Secret `TABPFN_TOKEN` 讀取憑證。執行第二格後用第三格匯出成果。另存到新 run 目錄，保留歷史實驗。

解壓成果包後，用具備 numpy、pandas、scikit-learn、matplotlib 的環境執行：

```powershell
python final_project/matbench_expt_is_metal/src/grouped_classifier/verify.py --output final_project/matbench_expt_is_metal/runs/grouped_classifier/<run-id>
```

嚴格驗算要求 180 個外折完整。中途檢視使用 `--partial`，Table 1 僅列完整 15 折的模型與切分組合。成績、配對差值和成本都從驗證後的逐折檔案產出。

第二個 Colab 時段使用 [分組 CPU notebook](../analyses/grouped_classifier_colab_cpu.ipynb)，僅安排分組 RF、CatBoost、調參 RF、調參 CatBoost，各 15 折。原 T4 負責官方調參 CatBoost，後續分組 TabICL／TabPFN 仍由 T4 執行。CPU supervisor 新增排程篩選及無 GPU 的硬體偵測，worker 原始碼、模型參數、切分、套件版本與權重規格照舊；兩份訓練器雜湊允許併入同一份驗算，每個 runtime 的硬體分開記錄。T4 完成官方批次後須避開已分派給 CPU 的四組。

沿用官方 fixed 預測前，verifier 額外對照兩份封存 runner 和現在的模型工廠，核對四個模型的建構呼叫完全一致。執行 manifest 的 numpy、pandas、scikit-learn、CatBoost、PyTorch、TabICL、TabPFN 七個版本也須與歷史紀錄逐項吻合。

多個 Colab 時段可各自輸出 ZIP。先用 `src/grouped_classifier/import_checkpoint.py <archive> <checkpoint-dir>` 匯入每份快照。若快照是累積式，可重複指定 `--after <previous-checkpoint-dir>`，逐檔比對後只保存新折。再用同目錄 `merge_checkpoints.py --output <merged-dir> <checkpoint-dir> ...` 合併。合併要求相同的切分、模型程式、候選表與套件版本，各時段的 CPU/GPU 記錄保留在 `session_provenance.json`。完全相同的重疊外折只計一次，若同一外折有兩份不同證據則拒絕合併。合併後以嚴格 verifier 做最終驗收。

更換 runtime 時，組包加上 `--resume`。Notebook 會先執行 `train.py --output <out> --deadline 1`，建立當前機器的 manifest 後停止排程。再用 `seed_resume.py --output <out> <checkpoint-dir> ...` 核對並帶入完成折，最後以該時段的截止時間啟動。匯入該時段的輸出時須指定相應 `--after`，避免把前一台機器的結果歸到新機器。

新版自動快照也會封存已完成三個內驗證折、尚未完成外測的調參候選。匯入時依凍結候選表檢查格式與分數範圍，另列為 `pending_candidates`，不列入 180 外折。只有新舊 runtime manifest 完全一致時才帶入候選，保留其來源 ZIP 與檔案 SHA256；環境不同則重算該候選。本機以已保存的實際候選檔演練兩條路徑。目前 Colab 正在跑的舊監控仍會保留完成外折，下一次開啟新版監控才會自動保存待續候選。

## 執行進度

以下是各時間點的歷史紀錄，其中的「目前」「尚缺」指當時狀態。最新結果見上方「結果」一節。

2026-11-30 更新：grouped TabPFN 15 折完成。最終 ZIP SHA256 `b75643afb562d566851e4e1331ed0bdfdb0dc28cf30e9c6e1ee29b37220bc3c9` 在 notebook、Drive 讀回副本與本機三處一致，匯入為 [checkpoint-17](../runs/grouped_classifier/colab-checkpoint-17/checkpoint.json)，合併 01–17 後嚴格驗算 **180/180**。

2026-11-30 更新：grouped TabICL 的 15 折已取得最終 ZIP 並核對 notebook SHA256，合併獨立驗算 **165/180**。grouped TabICL 外測 BA **0.917888 ± 0.000607**、AUC **0.972185 ± 0.000618**、Brier **0.061876 ± 0.000990**；± 為三個 seed 的五折平均樣本 SD。[目前完整表與配對結果](../runs/grouped_classifier/verified-165/report.md)。grouped TabPFN 已啟動，尚未取得完成折，不列入整組分數。

2026-11-30 更新：CPU 分片 A 的 5 折與 B 的 6 折均已下載並獨立驗算。加上原先 4 折，grouped 調參 CatBoost **15/15 折完成**，平均測試 BA **0.909740 ± 0.000707**、AUC **0.968744 ± 0.000106**、Brier **0.068375 ± 0.000075**。相對同 seed、同折 RF 的 ΔBA 為 **+0.175 ± 0.150 個百分點**，對 tuned RF 為 **+0.080 ± 0.035 個百分點**；± 為三個 seed 平均的樣本 SD。這些差值屬描述性比較，不能據 SD 宣稱統計顯著或等效。

現有全部合併驗算為 **150/180**，完整 10/12 個模型×切分組合。尚缺 grouped TabICL 及 TabPFN 各 15 折，因此尚不能回答 TabPFN 在未見元素集合是否維持優勢。[目前驗算報告與 Table 1](../runs/grouped_classifier/verified-150/report.md) · [逐折資料](../runs/grouped_classifier/verified-150/verified_folds.csv) · [配對摘要](../runs/grouped_classifier/verified-150/paired_summary.csv) · [各時段來源](../runs/grouped_classifier/verified-150/session_provenance.json)。

第一個 Colab 時段的硬體由執行 manifest 和網頁終端核對：x86_64 Linux，Intel Xeon 2.00 GHz，2 個邏輯 CPU，主記憶體 12,975 MiB，Tesla T4 顯存總量 15,360 MiB。RF／CatBoost 使用 CPU，TabICL／TabPFN 使用 CUDA。因內驗證在本時段執行，重用的官方 fixed 外測耗時仍按原始來源讀取，兩者需在成本表分開解讀。

- 事前規格、切分與執行程式提交於 `fddb512152a5a3b785e2efd9a8d47699e0282e73`。
- 本機三項檢查通過，其中完整重算前次 60 個官方固定模型外測。另以官方 RF 的一個外折重跑內驗證三折，演練歷史預測重用及獨立驗算。該次演練不列正式 Table 1。
- Colab 專用 T4 初始化成功，凍結環境已安裝。第一份檢查點已傳回本機並獨立驗算 **17/180** 個正式結果，含官方 RF 15 折和官方 CatBoost 2 折。[檢查點報告](../runs/grouped_classifier/colab-checkpoint-01/report.md) · [逐折 CSV](../runs/grouped_classifier/colab-checkpoint-01/verified_folds.csv) · [雜湊清單](../runs/grouped_classifier/colab-checkpoint-01/checkpoint.json)。
- 官方 RF 的三 seed 平均 ± SD：內驗證 BA 0.906902 ± 0.000445，外測 BA 0.914490 ± 0.000769。外測沿用逐筆機率已核對的歷史 RF；內驗證為此次 T4 runtime 的 CPU 訓練。CatBoost 仍在執行。
- [第二份檢查點](../runs/grouped_classifier/colab-checkpoint-02/checkpoint.json) 核對舊的 17 折證據完全一致，新增 6 個官方 CatBoost 折。兩份合併後，已獨立驗算 **23/180** 個外折。
- [第三份檢查點](../runs/grouped_classifier/colab-checkpoint-03/checkpoint.json) 新增 2 個官方 CatBoost 折。三份合併後已獨立驗算 **25/180** 折，官方 CatBoost 累計 10/15 折。
- [第四份檢查點](../runs/grouped_classifier/colab-checkpoint-04/checkpoint.json) 補齊剩餘 5 個官方 CatBoost 折，獨立驗算累計 **30/180** 折。官方固定 CatBoost 內驗證 BA **0.908181 ± 0.000691**、AUC **0.966370 ± 0.000100**，外測 BA **0.912996 ± 0.000200**、AUC **0.971826 ± 0.000398**、Brier **0.063644 ± 0.000467**。對同折 RF 的 BA 平均差為 **−0.149 ± 0.093 pp**。誤差為三個種子的樣本 SD，配對差由同 seed、同外折的結果計算。
- [第五份檢查點](../runs/grouped_classifier/colab-checkpoint-05/checkpoint.json) 驗算官方 TabICL 的前 2 折。既有 30 折證據逐檔一致，合併後共 **32/180**；官方 TabICL 未達 15 折，暫無整組成績。
- [第六份檢查點](../runs/grouped_classifier/colab-checkpoint-06/checkpoint.json) 補齊官方 TabICL 剩餘 13 折，累計 **45/180** 折。TabICL 內驗證 BA **0.912094 ± 0.000599**、AUC **0.970624 ± 0.000249**，外測 BA **0.921544 ± 0.001738**、AUC **0.976502 ± 0.000368**、Brier **0.058089 ± 0.000520**。對同折 RF 的 BA 差為 **+0.705 ± 0.248 pp**。誤差為三個種子的樣本 SD。
- 官方 RF、CatBoost、TabICL 的新內驗證 fit/predict 累計分別為 219.49、1,188.82、554.82 秒；原封存外測 fit/predict 為 101.58、352.44、227.98 秒，另列於 `costs.csv`，不計入本時段新增秒數。成本圖僅呈現滿 15 折的組合。
- 原排程首次進入 TabPFN 時因缺少授權退出。相同 runtime 的 `resume_colab.py` 監控已觸發續跑，沿用原指令與截止時間並開始官方 TabPFN 第 1 折。先前跑完的折不重算。使用已授權的單一 key，傳遞檔已刪除。
- 之後，Colab「Manage sessions」回報無活躍時段，原 runtime 及未匯出的結果無法從該工作階段取回。收到封存檔 SHA256 `19f6a0c045100fae5e3518652304f2c0c4c1dc0ffc5f68f7d6dfbfe12161331b`，本機已找到的 ZIP 皆不相符，尚待該封存檔本身。已啟用新的專用 T4，以六份已驗算快照恢復 45 折。新 runtime 的第一個正式排程為官方 TabPFN seed 5910 fold 0，證實已跳過原本的 45 折。此時段尚無新折可獨立驗算。

- [第七份檢查點](../runs/grouped_classifier/colab-checkpoint-07/checkpoint.json) 新增官方 TabPFN 15 折與官方調參 RF 3 折，累計 **63/180** 折。TabPFN 官方內驗證 BA **0.915830 ± 0.000472**、AUC **0.972018 ± 0.000278**，外測 BA **0.924180 ± 0.000402**、AUC **0.978369 ± 0.000334**、Brier **0.055424 ± 0.000333**。相對同種子、同折 RF 的 BA 差為 **+0.969 ± 0.052 pp**。四個固定模型的官方巢狀結果已齊，調參 RF 尚無整組成績。
- [第八份檢查點](../runs/grouped_classifier/colab-checkpoint-08/checkpoint.json) 補齊官方調參 RF 剩餘 12 折，累計獨立驗算 **75/180** 折。調參 RF 官方內驗證 BA **0.907885 ± 0.000191**，外測 BA **0.914354 ± 0.000469**，相對固定 RF 的配對差 **−0.014 ± 0.031 pp**。TabPFN 對同種子、同折調參 RF 高 **0.983 ± 0.024 pp**。誤差為三個種子的段落平均樣本 SD，差值只描述官方切分。官方調參 CatBoost 已開始，分組切分的外折待執行。
- [第九份檢查點](../runs/grouped_classifier/colab-checkpoint-09/checkpoint.json) 新增官方調參 CatBoost 前 3 折，合併獨立驗算 **78/180**。這三折各耗時約 **20.6–21.9 分鐘**。第二個 CPU Colab 時段已成功分配，依上述分工啟用分組 CPU notebook。
- 原 T4 時段最終顯示官方調參 CatBoost 6 折成功，下一折退出碼 `-9`，整個 supervisor 以 `1` 結束。Notebook 顯示成果 ZIP SHA256 為 `0bef6ca29d07977403e3e693a8c47ed3ade12a11c730889fbb09eb21aae2e74f`。該 runtime 已從 Colab 活躍時段清單消失，尚未取得同雜湊的 ZIP，因此僅前 3 折計入獨立驗算。續跑官方調參 CatBoost 時指定 `protocol='official'` 與 `model='catboost_tuned'`。
- [第十份檢查點](../runs/grouped_classifier/colab-checkpoint-10/checkpoint.json) 匯入 CPU 分流的 **36** 個外折，包含 grouped RF 與 CatBoost 各 15 折，以及 grouped 調參 RF 6 折。已用新舊 supervisor 的審查指紋合併並獨立重算至 **114/180**。分組 RF 測試 BA **0.907992 ± 0.000824**，分組 CatBoost 測試 BA **0.908049 ± 0.001244**。誤差為三個種子的五折平均樣本 SD；其他分組模型仍待完整結果。
- [第十一份檢查點](../runs/grouped_classifier/colab-checkpoint-11/checkpoint.json) 取自使用者提供的 `issue3-run (2).zip`。其 SHA256 與原 T4 顯示一致，補齊官方調參 CatBoost 第 4–6 折，並保存中斷外折的 3 組已完成內驗證候選，這些候選不計為外折。另一份 `issue3-latest (10).zip` 的 27 折與第十份檢查點逐檔一致。全部合併獨立驗算得到 **117/180** 折，官方調參 CatBoost 已驗算 **6/15** 折。
