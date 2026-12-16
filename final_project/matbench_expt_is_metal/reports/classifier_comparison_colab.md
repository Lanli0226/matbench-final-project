# 原有 Magpie 特徵上的固定分類器比較

四個模型皆完成 3 seeds × 官方 5 folds，已取回並獨立驗算。

## 問題與設計

只替換分類器，保留原始 **4,921 筆／132 欄 Magpie**、官方五折、三個 seeds（5910／5911／5912）及嚴格 `p > 0.5`。不新增材料資料、元素表、嵌入、特徵、集成或調參。資料為金屬 2,451、非金屬 2,470；一筆代表組成與實驗金屬性，無法區分同組成的不同晶相。[完整事前規格與來源](classifier_comparison_protocol.md)。

這是固定分類器移植與消融比較，並非完整重現 TabICL／TabPFN 論文的全部資料與預算。TFM 預訓練權重已獲使用者允許；其預訓練成本不等同 RF／CatBoost 的從零擬合。本次沒有送出材料資料至 PriorLabs 遠端推論 API，key 僅用於官方權重授權，推論在專用 Colab T4 執行。

模型時間上限為 RF 15、CatBoost 30、兩個 TFM 各 60 分鐘，並非等時計算預算；本輪也沒有 HPO 或內驗證選型。因此可比較相同資料／切分下的固定設定，不能宣稱滿足完整論文重現或等調參預算比較。

## 獨立驗算結果

| 分類器 | 完整折數 | BA（三 seed 平均 ± SD） | probability AUC（三 seed 平均 ± SD） | 相對 RF BA 差（百分點 ± SD） |
|---|---:|---:|---:|---:|
| rf | 15/15 | 0.914490 ± 0.000769 | 0.972574 ± 0.000138 | 基準 |
| catboost | 15/15 | 0.912996 ± 0.000200 | 0.971826 ± 0.000398 | -0.149 ± 0.093 |
| tabicl | 15/15 | 0.921544 ± 0.001738 | 0.976502 ± 0.000368 | +0.705 ± 0.248 |
| tabpfn | 15/15 | 0.924180 ± 0.000402 | 0.978369 ± 0.000334 | +0.969 ± 0.052 |

每 seed 先對五折等權平均，再報三 seeds 的平均與**樣本 SD**。差值使用同 seed 的 RF 配對計算；不是挑最佳 seed。五折 SD 另存 [完整摘要](../runs/classifier_comparison/colab-t4-20261126/verified_summary.json)，各折 BA／AUC／accuracy／F1／AP／MCC／Brier、計時與記憶體見 [CSV](../runs/classifier_comparison/colab-t4-20261126/verified_folds.csv)。AUC 均使用正類機率，不能與舊榜單的 hard-label AUC 混用。

![各模型平均 BA 與三 seed SD；自製圖](../runs/classifier_comparison/colab-t4-20261126/comparison.png)

RF 的 Colab BA／AUC 與本專案先前 Windows 重現均值相同（0.914490／0.972574）；此次仍使用實際 Colab 重跑的 15 折作對照。CatBoost 的平均 BA 未改善。TabICL 的平均 BA 比 RF 高約 **0.705 個百分點**，三 seeds 的配對差 SD 約 0.248 個百分點；其折間波動仍約 0.772 個百分點，因此只報本輪平均較高，不宣稱已建立穩定顯著勝出或跨化學系統泛化的證據。

**TabPFN 的平均 BA 最高：0.924180 ± 0.000402**，相對 RF 為 **+0.969 ± 0.052 個百分點**；15 個 seed×fold 組合均高於各自的 RF。這 15 個組合並非 15 份獨立測試集，不能據此聲稱強統計顯著性。TabPFN 與 TabICL 的平均差約 0.264 個百分點，小於兩者折間波動，本輪不宣稱兩者已分出穩定勝負。

## 資源與來源

| 分類器 | 15 折 fit 總秒數 | predict 總秒數 | RSS 峰值 GiB | torch allocated VRAM 峰值 GiB |
|---|---:|---:|---:|---:|
| rf | 98.96 | 2.61 | 0.327 | 0.000 |
| catboost | 352.33 | 0.11 | 0.327 | 0.000 |
| tabicl | 48.31 | 179.66 | 1.200 | 3.589 |
| tabpfn | 18.11 | 361.50 | 2.502 | 8.690 |

時間為正式折 fit／predict 加總，不含環境安裝、checkpoint 下載、資源 pilot 與匯出；TFM fit 多為建立前處理／context，不能與從零訓練的 fit 時間直接解讀為相同成本。RSS 為每秒抽樣的子行程記憶體，可能漏掉瞬間峰值；VRAM 為 PyTorch allocated 峰值，不是整張 GPU 的總使用量。

實際環境：Python 3.12.3、Linux、Tesla T4，完整套件版本見 [manifest](../runs/classifier_comparison/colab-t4-20261126/manifest.json)，隔離環境保存 [uv.lock](../environments/classifier_comparison/uv.lock)。原始資料、切分與特徵 SHA256 均先核對；原始機率、指標、資源及程式快照保存在 run 目錄。

RF／CatBoost／TabICL 的執行來源為 `16f4137cd7510e0a80d975e036049ff9d3eea214`。TabPFN 在 fit 前發現官方 helper 回傳字串，程式誤用 `.exists()`，修正為 `Path(...)` 後以 `d9728382703f6b9484c3fca06c36a04481894b8c` 在獨立目錄執行；模型設定不變，前三模型不重跑、不改寫。整合結果時，TabPFN 的 model-specific source manifest 與 provenance 另外保存，避免混用程式版本。

TabICL 固定 checkpoint `tabicl-classifier-v2-20260212.ckpt`，SHA256 為 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`。TabPFN 固定 `tabpfn-v3.5-20260909.safetensors`，SHA256 為 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`；首次 fit 前固定，後續逐折核對。

TabPFN 的 pilot 曾出現 allocator 顯存配置警告；事前固定的 memory-saving 模式自行完成配置重試，pilot 與 15 個正式折皆成功。未手動減少樣本、特徵、估計器或精度。正式折的 allocated 峰值不包含所有 allocator reserved 記憶體，不能保證其他 GPU／環境同樣通過。

## 執行修正與驗證邊界

私人 repo 的網頁 GitHub OAuth 不提供 shell clone 憑證，改為上傳最小來源包並逐檔核對 hash。[初次錯誤](../runs/classifier_comparison/initial-private-clone-failure.txt)及[暫時無 GPU 紀錄](../runs/classifier_comparison/colab-t4-unavailable.txt)保留。未使用 mylinux、Google Colab CLI，未升級或購買 GPU。

原匯出程式繼承 Colab 的 inline backend，與隔離環境不相容，已固定 headless Agg。原 TFM 指標與 CSV 曾使用 float32，Brier 重算最大差為約 `7.73e-9`（TabICL）；保存原始資料，不改數字。驗算只對 Brier 使用一個 float32 epsilon（約 `1.19e-7`）的明確容差，其餘指標為 `1e-12`；報表中的 Brier 使用保存機率重新以 float64 計算。各折誤差有記錄，且另在暫存副本加入 `1e-4` 錯誤，確認驗算會拒收。

逐折自動匯出曾在 RF 第 15 折因繪圖 backend 中斷，背景訓練繼續；並非每一折都完成即時本機備份。後來以完整快照取回已完成的所有預測，再獨立驗算；原錯誤保留在 executed notebook。

本機八項檢查通過，包含原始輸入、閾值與獨立指標、ID／label 錯誤、RF 參數、TabPFN helper 字串路徑、notebook code 編譯、跨平台 inventory 路徑、截止後不啟動 worker；另以真實保存預測驗證 Agg 修正與 artifact inventory。Inventory 統一使用 POSIX 路徑，且檢查所列證據皆已納入 Git。瀏覽器下載事件未回傳時，以 Colab 可見輸出傳回同一 zip 並核對 SHA256，不把雲端顯示「Downloading」視為已取回。

[Executed notebook](../analyses/classifier_comparison_colab.executed.ipynb) 保留實際 Colab 訓練與診斷紀錄，移除傳輸載荷及憑證上傳輸出。Colab snapshot 在最後封包 cell 執行中取得，該 cell 的最後 stdout 未落入 snapshot；末尾另附實際執行的本機 60 折驗算 cell，明確標記 Windows 環境，不冒充 Colab 輸出。乾淨的 [重跑入口](../analyses/classifier_comparison_colab.ipynb) 與此歷史紀錄分開保存。

本次專用 T4 已於 **2026-11-26 20:54:52（台北）**釋放；從首次初始化至釋放未滿一小時，沒有操作其他 session。[傳輸核對紀錄](../runs/classifier_comparison/transfer_receipts.json)、[分模型來源](../runs/classifier_comparison/colab-t4-20261126/execution_sources.json)與[本機後處理來源](../runs/classifier_comparison/colab-t4-20261126/postprocessing.json)可供追溯。

`final_project/.env` 未追蹤且被 Git 忽略。PriorLabs key 已由官方只讀端點確認有效且接受 3.5 授權；僅傳遞單一 key 至 runtime 記憶體，傳遞檔已刪除，不放進程式、notebook source、報告或成果包。授權通過不代表模型已完成。

## 解讀、限制與下一步

這個實驗檢查同一組元素統計描述符換分類器的效果，沒有測試新增物理特徵或物理限制的因果貢獻。TFM 的合成先驗與非線性交互作用可能有助低樣本表格分類，但這是機制假說，不是本次比較已證明的物理機制。

官方測試折在先前專題工作已被查看；本次固定設定後不再依外測分數選超參數，屬探索性比較。三 seeds 不足以支持強顯著性主張；差異落在折間波動內時不宣稱明確勝出。TabICL 的 132 欄超過作者列出的預訓練欄數 2–100。composition-only 與官方隨機切分亦不代表新晶相或未見元素組合泛化。

下一步可事前固定元素集合互斥的切分，再比較已固定的 RF 與候選模型；仍使用同一份原始資料。這是建議，**本次沒有額外執行或用新切分選模型**。

人工智慧工具：OpenAI Codex 協助規格、程式、官方 API 核對、瀏覽器操作與報告；所有成績由保存的逐筆預測及本機獨立驗算支持。
