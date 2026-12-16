# e-means 能否幫助目前的金屬分類？

日期：2026-11-26。**結論：差異落在折間波動內，依事前規則視為平手；此固定設定沒有改善證據。**

## 它是分群方法，分類效益需要實測

使用者提供的是 Faiss 的 [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)，用於加速 k-means 型分群。它不直接用金屬／非金屬標籤學分類，作者所述速度／分群 loss 效益不等於分類準確率提升。

本次實際使用官方 **faiss-cpu 1.16.0 發布版**的 NumpyEmeans，而不是宣稱執行當前 main。發布版 commit 為 `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a`；[使用者連結當時的 main](https://github.com/facebookresearch/faiss/tree/0c0f203669a5b7493260b268351280064f8fe561/contrib/e_means) 已新增部分原生 helper 與不同 revival 行為，無法只替換 Python 檔就搭配舊 wheel。版本差異使本輪不能代表最新 main 的效果。

## 只用原資料，改一個分群表示開關

- 原 **4,921 筆、原 132 欄 Magpie**、原金屬標籤、官方五折及三個種子 5910／5911／5912；沒有新增材料、物性表或其他任務標籤。
- A：原 132 欄 → 500 棵 RF。B：原 132 欄保持原值，另加 **16 欄由原資料導出的群中心平方距離** → 同一 RF。B 的總維度是 148，並非宣稱特徵數沒變。
- 每折只以訓練列 fit StandardScaler，再用標準化訓練資料 fit e-means，固定 **16 群、5 passes**。測試資料只 transform 與計算到固定中心的距離，不參與 scaler、分群或任何標籤映射。
- 未直接使用 train 回傳的群編號作分類答案。分群不讀標籤，RF 仍只用該折訓練標籤；完整 16 中心距離另行計算，沒有誤把最近中心的一個距離當成 16 欄。
- 兩組都明確固定每次分裂 **11 個候選欄位**，與原 132 欄 sqrt 規則的有效數量相同。其他 RF 參數、500 棵樹、bootstrap、種子與 `p>0.5` 門檻相同。A 重跑與舊基準機率／硬標籤吻合。
- 實際完成 **30 次 RF 訓練＋15 次訓練折分群**，沒有調參或追加 k 搜尋。[事前規格](e_means_protocol.md) 在正式訓練前固定。

## 結果與配對差

| 指標 | A：原 RF，跨種子均值 ± SD | B：RF＋e-means 距離，跨種子均值 ± SD | 配對差：均值 ± 跨種子 SD（百分點） |
|---|---:|---:|---:|
| balanced_accuracy | 0.914490 ± 0.000628 | 0.911710 ± 0.000690 | -0.278 ± 0.110 |
| roc_auc | 0.972574 ± 0.000113 | 0.970796 ± 0.000126 | -0.178 ± 0.005 |
| accuracy | 0.914516 ± 0.000628 | 0.911739 ± 0.000691 | -0.278 ± 0.110 |
| f1 | 0.913609 ± 0.000627 | 0.910708 ± 0.000662 | -0.290 ± 0.106 |

每個種子先取五折平均，表中 SD 是三個種子均值的母體 SD（ddof=0），不是五折間 SD 或信賴區間。

| Fold | A：三種子平均 BA | B：三種子平均 BA | 配對差 ± 跨種子 SD（百分點） |
|---|---:|---:|---:|
| fold_0 | 0.916699 | 0.908917 | -0.778 ± 0.254 |
| fold_1 | 0.918643 | 0.916607 | -0.204 ± 0.220 |
| fold_2 | 0.908502 | 0.906458 | -0.204 ± 0.249 |
| fold_3 | 0.923100 | 0.920365 | -0.273 ± 0.315 |
| fold_4 | 0.905507 | 0.906201 | +0.069 ± 0.291 |

五個逐折 BA 差先跨種子平均後，差值均值為 **-0.278 個百分點**，折間樣本 SD（ddof=1）為 **0.309 個百分點**。事前規則：均值絕對值不超過此 SD 時視為平手。差異落在折間波動內，依事前規則視為平手；此固定設定沒有改善證據。 此為描述性規則，五折訓練集重疊，不能當成正式等效或顯著性檢定。

![e-means 分群表示的配對分類差異](../analyses/figures/rf_e_means/official-fivefold/paired_differences.png)

## 如何解讀

目前距離區塊是原 132 欄的重新表達，沒有新增與金屬標籤有關的物理測量。群中心最佳化的是向量距離，不是金屬分類損失；得到更低分群 loss，也不保證更高 BA 或 AUC。固定候選欄位數時，新增的 16 欄也會重新分配 RF 分裂機會，可能引入冗餘或不適合此任務的幾何表示；本輪沒有額外消融證實哪個機制造成差距。

本輪沒有 Lloyd k-means 對照，不能判定 e-means 的最佳化方式是否優於一般分群。本資料每折約 3,936 筆，遠小於作者主要大型向量效能場景；scaler＋分群＋距離計算在本機平均約 **0.134 秒／折**，這不是 e-means 相對 k-means 的加速比，也不是跨硬體保證。

這份結果只適用於當前版本、固定 16 群／5 passes、Magpie 空間及 RF 距離特徵用法。不據此宣稱所有 e-means 分類用途都有效或無效；也不在看到結果後更換 k、特徵縮放或分類門檻。

## 證據、來源與重跑

- 三項小型檢查通過：CPU 分群可執行、每個中心都有正確距離欄、測試 transform 不改 scaler、RF 候選數固定與異常欄位拒絕。
- [獨立驗算](../runs/rf_e_means/official-fivefold/verification.json) 重讀官方標籤、切分與原矩陣，核對 3 × 4,921 筆樣本、15 個配對 folds、scaler 均值／方差與 train IDs；30 次 RF 完成事件完整。
- 原基準矩陣與預測的 SHA256 不變；[manifest](../runs/rf_e_means/official-fivefold/manifest.json) 保存原始檔、程式、鎖檔與 Faiss 模組指紋，[summary](../runs/rf_e_means/official-fivefold/summary.json) 保存各折與跨種子數據。每折保存 centers／scaler、A/B 機率與指標。
- Faiss 是新增的選用軟體依賴；其他原鎖定套件版本逐一核對不變。原 RF 及單調實驗的舊鎖檔仍保留在各自 provenance。此處的「只用原資料」不代表不能安裝實作該方法所需的軟體。
- 已使用過的官方測試集仍屬探索性基準，沒有全新保留測試集，也未完成最新 main／原論文速度重現。
- 重跑請依[任務 README](../README.md)使用 `--extra e-means` 與新的輸出目錄，避免覆蓋舊證據。

主要來源：[官方發布版 README](https://github.com/facebookresearch/faiss/blob/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means/README.md)、[CPU 原始碼](https://github.com/facebookresearch/faiss/blob/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means/e_means.py)、[PyPI 發布版](https://pypi.org/project/faiss-cpu/1.16.0/)。OpenAI Codex 協助查證、程式、執行與獨立驗算。本輪未 commit／push。
