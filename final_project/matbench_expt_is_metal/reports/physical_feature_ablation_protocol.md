# Issue #4 特徵群組消融事前規格

研究問題：保留同一 4,921 筆材料、標籤、5-fold 切分和固定分類器時，移除一組既有 Magpie 欄位是否改變 BA、probability AUC 與 Brier。RF 與 TabPFN 分別相對自己的 Full 基準計算配對差。資料、特徵及切分使用 issue #3 的固定 hash；切分 manifest SHA256 `93a0a89401136becb19af0e33d90f6043d7cc16be26606ff74787c91b530dc2b`。

| 代號 | 移除完整元素性質的所有六項統計量 | 保留欄數 |
|---|---|---:|
| A | 無 | 132 |
| B | Electronegativity | 126 |
| C | NsValence、NpValence、NdValence、NfValence、NValence | 102 |
| D | NsUnfilled、NpUnfilled、NdUnfilled、NfUnfilled、NUnfilled | 102 |
| E | Number、MendeleevNumber、AtomicWeight、Row、Column | 102 |
| F | CovalentRadius、GSvolume_pa | 120 |

F 的 GSvolume_pa 是原有 Magpie 元素基態每原子體積欄位，並非新增材料結構或外部資料。E 與 F 的物理關聯不是互斥的，代號間移除的原始欄位互斥。C/D 同時移除總數欄，但其他特徵可能保留電子填充的代理資訊。各欄名稱、統計量、群組與實際保留／刪除欄位見 [特徵表](../runs/physical_ablation/preregistered/feature_group_map.csv)及 [定義與矩陣 hash](../runs/physical_ablation/preregistered/representations.json)。

## 分組規則與代理特徵

分組依元素性質的定義決定，在正式外測前固定；不使用 feature importance、SHAP、相關係數或外測分數挑欄位。以整個性質的六項統計量為單位，各組移除的原始欄位互斥。

E 組於 2026-11-30 加入 `MendeleevNumber`：它與 `Number`、`Row`、`Column` 同樣編碼元素在週期表上的排序。同日依標準化相關矩陣再加入 `AtomicWeight`（保留 114 → 102 欄）：它的物理意義是質量，但與 `Number` 的 |r| 約 1.000（mean 統計量 r = 0.999），保留它會使 E 組幾乎沒有移除週期位置資訊。`GSvolume_pa` 是元素基態每原子體積，受晶體結構與鍵結影響，不等於單純的原子大小。`NValence`、`NUnfilled` 只有 `mean` 等於 s、p、d、f 分項之和，其餘統計量不是分項的加總。

下表是只讀特徵矩陣、不讀標籤的稽核：用保留欄以線性迴歸與 ExtraTrees 重建每個被移除欄（隨機列 5-fold，逐欄取兩者較高的交叉驗證 R²）。它揭露代理特徵的強度，不是分組依據，也不能預測 BA 變化。隨機列切分讓相似組成可能分在不同折，R² 可能偏高。逐欄數值見 [proxy_audit.csv](../runs/physical_ablation/preregistered/proxy_audit.csv)，由 `src/physical_ablation/proxy_audit.py` 產生。

| 組 | 移除欄數 | R² 中位數 | R² 最小值 | R² ≥ 0.95 欄數 |
|---|---:|---:|---:|---:|
| B | 6 | 0.980 | 0.966 | 6 |
| C | 30 | 0.957 | 0.385 | 16 |
| D | 30 | 0.898 | 0.136 | 5 |
| E | 30 | 0.945 | 0.843 | 13 |
| F | 12 | 0.970 | 0.883 | 7 |

132 欄標準化後的 Pearson／Spearman 相關矩陣見 [correlation_audit](../runs/physical_ablation/correlation_audit/)，由 `src/physical_ablation/correlation_audit.py` 產生。調整 E 組後仍有跨組高相關：`Column`↔`NpValence`（E↔C，|r| 1.000）、`NpValence`↔`NpUnfilled`（C↔D，0.994）、`MendeleevNumber`↔`Electronegativity`（E↔B，0.919）、`NsValence`↔`NsUnfilled`（C↔D，0.918）、`Row`↔`CovalentRadius`（E↔F，0.909）。保持各組互斥就無法同時刪除這些代理，因此不再改分組，在結果中揭露。

多數被移除欄可由保留欄高度重建。某組移除後分數未下降，只表示在其餘欄位保留時未觀察到額外預測資訊，不能說該物理性質不重要。各組移除 6–30 欄不等，不以 ΔBA 大小直接排定物理性質重要性。

## 假說及執行

- 電負度差異可近似鍵結與電子轉移傾向；移除 B 後若分數下降，表示這組資訊對本設定有額外預測價值。無下降或改善則不支持此方向。
- 價電子填充及未填滿軌域與能帶填充可能相關；C、D 分別測試這兩類資訊。群組移除造成的變化也可能由冗餘描述符或 TabPFN 對欄位數的處理產生，不能直接推斷物理因果。
- E 測試週期表位置，F 測試共價半徑和既有元素基態體積。兩者同樣可能與原子序、價電子和其他剩餘特徵相關。
- 預定完整 scope：official + grouped 各 5 folds × 3 seeds（5910、5911、5912）× RF fixed、TabPFN 3.5 fixed × A–F，合計 **360 個外折**。目前不縮減組別。未經團隊明確決定，不因資源限制挑選外測組別。
- RF 固定 500 trees、max_features=11、seed 與 2 threads；TabPFN 固定已封存 SHA256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`、8 estimators、CUDA FP32、fit_preprocessors 與記憶體節省模式。模型 factory 沿用 issue #3。
- 每個模型組直接使用官方或 grouped 外折 train 擬合，無外測調參、校準或門檻選擇。正類 metal，預測嚴格 p>0.5。兩模型及六組均採相同 seed / fold。完整 A 組可由同一程式重算，避免在尚未核對 issue #3 grouped TFM 完整結果前宣稱重用。
- 每次 Colab 時段上限四小時，最後 10 分鐘停止排新工作，單外折最多 30 分鐘。失敗保留 log／exit code；不降低樣本、欄數或估計器來補成功。執行前掛載已授權的 Google Drive，定期備份程式、日誌、檢查點和結果，並核對檔案完整性。

## 腳本狀態與驗算

**事前測試偏差**：本規格尚未提交時，為檢查 worker，Codex 實際執行並查看了 official／RF／B／seed 5910／fold 0 外測，BA 為 0.911616。原預測與 hash 保存在 [preprotocol-smoke](../runs/physical_ablation/preprotocol-smoke/)。此折外測已被查看，不是盲測；該測試不納入正式 360 折或用來調整組別／參數。後續結果須揭露此偏差，不能宣稱所有消融外測在規格固定前均未查看。

`src/physical_ablation/spec.py` 建立遮罩和特徵清單，`train.py` 使用獨立 worker 儲存概率、模型／欄位／時間、錯誤與資源紀錄；`verify.py` 不匯入訓練器，核對官方 ID/label/order、決策及 BA/AUC/Brier，按 seed 和 fold 分別報 ddof=1 的 SD，並按相同 seed/fold 相減。不同 protocol 不做配對檢定。

目前為**程式準備階段**。完整 360 折、GPU 實際執行、雲端備份、完整重跑及正式 Table 2／圖均尚未完成。既有官方測試折已被查看，本輪仍屬探索性分析。不能用消融結果宣稱模型學到特定電子物理機制。

AI 使用：Codex 協助程式、欄位核對與規格整理；實驗數據以逐筆預測及獨立驗算為準。
