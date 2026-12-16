# Issue #3 事前規格

使用原始 4,921 筆材料、原標籤、132 欄 Magpie 與既有固定權重。問題是 TabPFN 在未見元素集合和經內驗證調參的傳統基準上是否仍保持平均 BA 優勢。

- 外層沿用官方五折與新增 StratifiedGroupKFold 五折（shuffle=True，5910）。pymatgen Composition 解析原化學式，以排序後的元素符號集合分組。保留所有原始列與重複組成，分組切分把同元素集合留在同折。
- 各外層訓練集以三折內驗證，官方使用 StratifiedKFold，分組使用 StratifiedGroupKFold，shuffle=True，5910。所有模型、候選及三個模型種子 5910、5911、5912 共用 manifest 的切分和順序。內層 train 為 outer train 減 inner validation。split SHA256 為 `93a0a89401136becb19af0e33d90f6043d7cc16be26606ff74787c91b530dc2b`。
- 固定 RF、CatBoost、TabICL v2、TabPFN 3.5 沿用前一輪 factory 與 classifier_comparison/uv.lock。權重 SHA256 在 spec.py、模型 factory 與歷史證據皆可核對。官方固定模型僅補 inner 分數並以原逐筆機率重用 test。
- RF 調參 12 組為 `max_features=(11,22,44)` × `min_samples_leaf=(1,3)` × `max_depth=(None,16)`。500 棵樹與其他設定沿用 fixed。
- CatBoost 調參 12 組為 `depth=(6,4,8)` × `learning_rate=(.03,.06)` × `l2_leaf_reg=(5,10)`。1500 iterations 和其他設定沿用 fixed。兩組皆用列出的笛卡兒積順序，右側軸變動最快，候選 0 為 fixed。
- 每候選三折等權平均，先比 BA，再比 probability AUC，最後取列表較前者。選完才 refit 整個 outer train，外測採嚴格 p>0.5。所有模型與候選包含同樣的原始特徵。
- 完整為 180 個外折，其中 60 個官方 fixed test 可重用。獨立 verifier 核對資料、切分、候選選擇、ID/label/order、決策與七項指標（容差 1e-12，新分數先把機率轉 float64）。每組先五折平均得 seed SD，另先跨 seed 平均得 fold SD，皆 ddof=1。同 protocol、seed、fold 配對。
- 以 Colab 專用 T4 執行，CPU 方法使用兩執行緒。每次執行最多四小時，預留十分鐘匯出，每個外層 worker 上限 30 分鐘。候選逐組原子落盤，可重用相同 manifest 下的已驗證產物。worker 失敗則保存退出碼與日誌、停止該次排程。後續 session 確認環境一致後續跑。TFM 設定與權重保持固定。
- 官方與 grouped 都使用已知資料，結果屬探索性比較。SD 不當作 CI，重疊折不視為獨立樣本。分組僅測未見元素集合。相同候選數與內層折數代表相同搜尋機會，計算預算依實測另列。TabICL 輸入超過報告列出的預訓練欄數。
