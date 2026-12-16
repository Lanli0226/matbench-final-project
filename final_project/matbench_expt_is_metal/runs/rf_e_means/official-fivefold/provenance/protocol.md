# e-means 對金屬分類是否有幫助：事前規格

日期：2026-11-26。使用者提供 Faiss e_means 連結，要求評估分類用途並嘗試。遵循只用原資料、單變因對照、保留官方切分及完整證據的專題規則。

## 方法定位與版本

e-means 是無監督 k-means 型分群最佳化方法，不直接學習金屬／非金屬標籤。作者的加速數字針對分群收斂，不能換算成分類準確率提升。

使用官方 `faiss-cpu==1.16.0` wheel 內的 `faiss.contrib.e_means.NumpyEmeans`，CPU backend。對應官方 release commit `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a`。使用者連結的 main 最近修改 `0c0f203669a5b7493260b268351280064f8fe561`（2026-11-25）已有不同的原生函式／revival 實作，與此發行版不同。本輪不將新版 Python 檔硬套到較舊 binary，也不宣稱重現最新 main 或論文的十倍加速。

## 原資料及唯一實驗開關

兩組都使用原本 4,921 筆、原 132 欄 Magpie、原金屬標籤、官方五折，三個種子 5910、5911、5912；不加入任何外部材料資料或物性表。

- **A**：原始 132 欄 → RF。
- **B**：原始 132 欄保持不動，另附加 16 欄「到 e-means 群中心的平方距離」→ 相同 RF。

唯一開關為是否加入這個分群表示區塊。這 16 欄只由原 132 欄導出，不是新的測量或外部資料；B 的輸入維度因此是 148，並非宣稱維持 132 欄。

每折的 StandardScaler **只 fit 訓練列**，接著在該訓練折的標準化 float32 矩陣訓練 e-means。測試資料只能 transform 並計算到已固定中心的距離。中心數事前固定為 16，`nepochs=5`、種子與 RF 相同，不試多個 k，不看測試結果後改參數。分群不接收標籤；不在完整資料或 train+test 上分群。

e-means 的 `assign` 只返回最近中心與距離，不能拿來當全部 16 欄。此處從固定中心直接計算全部平方距離。每折／種子重新建立分群器。

## 相同分類預算與控制

兩組各重新訓練 15 次 RF，總共 30 次，每次 500 棵。其他 RF 設定沿用原基準，無單調約束、調參、重採樣或門檻改變。使用 `P(metal)>0.5`。

原 132 欄下 `max_features='sqrt'` 實際為每次 11 個候選欄位。為避免 148 欄時自動變成 12，本輪 A/B 皆明確設定 `max_features=11`。A 的預測必須與原基準吻合（機率絕對容差 1e−12，硬標籤完全一致），否則停止而不歸因給 e-means。

Faiss 作為選用依賴；不升級原鎖定環境的既有套件。執行前核對原環境版本，記錄新增依賴與 lock hash。

## 評分與限制

主指標 BA，另報 probability ROC AUC、accuracy、F1。每個種子先取五折平均，跨種子 SD 與折間 SD 分開。比較逐種子逐折 B−A；將每折先跨種子平均的五個 BA 差求均值與樣本 SD。若均值絕對值不超過該 SD，依描述性規則視為平手，不當作正式等效或顯著性檢定。

不依分數挑種子或追加 k 搜尋。本次僅回答「此固定分群表示是否幫助目前 RF」；沒有 k-means 對照，不能把改善單獨歸功於 e-means 相較 Lloyd 的最佳化機制，也不能驗證作者在大規模向量上的速度主張。約 3,936 筆訓練資料遠小於官方效能測試規模。

官方基準已被團隊使用過，本次仍是探索性評估。若有幫助，下一步才另立規格比較同中心數的 Lloyd k-means 與 e-means；本輪不在看過結果後追加該實驗。

來源：[官方 README](https://github.com/facebookresearch/faiss/blob/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means/README.md)、[發布版 CPU 實作](https://github.com/facebookresearch/faiss/blob/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means/e_means.py)、[使用者提供的 main](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)。
