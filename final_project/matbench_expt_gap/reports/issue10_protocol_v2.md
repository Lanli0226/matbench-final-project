# Issue #10｜實驗能隙兩階段回歸事前規格

第 2 版供審查。優化與正式測試採本機 CPU，輸入沿用改善階段的 Colab 正式產物。經使用者核准後，將版本、SHA256 與 Git revision 記入 manifest，再開始內驗證。規格依 [issue #10 驗收第 1 項](https://github.com/Lanli0226/matbench/issues/10) 與 [PHYS 5910 課程期末專題要求](../../README.md#課程期末專題要求) 設定。

## 研究問題與改善判準

由化學組成預測實驗能隙時，在訓練資料沒有出現過的元素集合上，共用 Magpie 特徵、HistGradientBoosting 家族與調參上限的兩階段模型 B，是否比直接回歸 A 降低全體 MAE？主張為 grouped 的配對 ΔMAE（B − A）小於 0 eV。期待 B 降低真零能隙樣本的誤差貢獻，且零組收益足以抵銷可能增加的正組誤差。

已看過的官方 OOF 顯示，HGB 的零、正組誤差貢獻分別為 0.1772、0.2589 eV，Zhuo 移植為 0.1270、0.2699 eV。這兩個歷史模型的特徵與設定有別。此輪先在每折計算真零組的絕對誤差和除以該折全體筆數，再比較 B − A 的折等權貢獻差；預期小於零。若 B 的全體 MAE 較低，但零組貢獻差大於或等於零，則全體結果與預期錯誤機制分開報告。正組同樣報貢獻差，並列近零正值的 MAE、預測恰為零的筆數及案例。[改善報告](issue10_improvement.md#新外測前固定的錯誤判準)

## 資料、切分與已看過的結果

每筆是以化學組成表徵的實驗能隙紀錄，單位 eV。Matbench v0.1 共 4,604 筆，2,450 筆為零，2,154 筆為正。保留重複組成及原始標籤。使用正式 Magpie 矩陣的 132 欄、保存的 ID／欄位順序與固定元素表填補，無樣本填補或縮放，也不輸入 is_metal 標籤。資料來源、授權與重複組成詳見 [資料卡](issue10_improvement.md#資料卡)。

| 凍結輸入 | SHA256 |
|---|---|
| downloads/matbench/matbench_expt_gap.json.gz | 783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2 |
| matbench/matbench_v0.1_validation.json | 94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d |
| runs/colab-issue10-improvement/result/splits.json | 7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6 |
| runs/colab-issue10-improvement/result/magpie/features.npz | 13bb6d1b0c0256e3c1412f89d191d6660522dfd2df03680bbe785b5236216d66 |
| 改善階段 uv.lock | d60bb2232993937c2f2081158d936c5f7a7575084c0de56e70f7fd9b78ace175 |

正式輸入取自 [Colab 雜湊清單](../runs/colab-issue10-improvement/result/checkpoint.json) 與 [匯入收據](../runs/colab-issue10-improvement/import_receipt.json)。開跑前逐一重算雜湊，核對真值、矩陣有限值、ID 和欄位順序。改善階段的完整 ZIP 及來源 SHA256 保留於收據。

- **主要 protocol 為 grouped。** 使用正式的外五折、內三折，切分 seed 5910，依 gap > 0 分層。元素集合鍵為排序後的元素符號。驗證每筆恰一次外測，在各外訓練折恰一次內驗證，內外訓練與留出之間的群組交集均為零。
- **官方五折為對照。** 使用同一正式切分檔中的官方外五折及固定內三折。保留官方既有跨折重複組成與元素集合重疊。三次模型訓練種子 5910、5911、5912 共用兩套固定切分。每個模型或元件以該次種子設定 random_state 或 random_seed。
- 本組已看過官方五折首輪 HGB 與 Zhuo 移植的預測和誤差，也看過第二輪官方與舊 grouped 五折的寬能隙選材結果。新 grouped 是同一批 4,604 筆、同一批 3,705 組元素集合的新分派，與舊折的交集已公布。本輪只在規格及內驗證選擇凍結後評估一次新外測。榜單是外部參考。[首輪基準](../../reports/06-four-task-results.md) · [Zhuo 移植](../../reports/round2-zhuo.md) · [第二輪選材](../../reports/round2-screening.md) · [折交集](../runs/colab-issue10-improvement/result/prior_fold_overlap.csv)

## A、B 與直接回歸基準的固定候選

**A 直接回歸**使用 HistGradientBoostingRegressor 在當次訓練折的全體列擬合平方損失。**B hurdle** 使用 HistGradientBoostingClassifier 在同一訓練折擬合 gap > 0，取正類機率 p；另一個 HistGradientBoostingRegressor 只在同折真值為正的列擬合平方損失，預測 r。B 每個候選的兩個元件套用同一列 HGB 參數。A 的預測與 B 的 r 均在組合前取 max(0, 預測)，全體與分組的評分都使用最終輸出。[HGB API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) · [分類 API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)

| 候選 | max_iter | learning_rate | max_leaf_nodes | min_samples_leaf | l2_regularization |
|---|---:|---:|---:|---:|---:|
| H01 | 150 | 0.08 | 15 | 20 | 0 |
| H02 | 150 | 0.08 | 31 | 20 | 0 |
| H03 | 250 | 0.04 | 15 | 20 | 0 |
| H04 | 250 | 0.04 | 31 | 20 | 0 |

HGB 固定 max_bins=255、early_stopping=False，回歸 loss=squared_error，分類 loss=log_loss；其餘參數用已鎖版預設並寫入 manifest。H02 是首輪 HGB 的固定設定，另報其未截斷預測作歷史銜接的固定基準。H02 的原始預測與相同設定的 fit 可重用。

B 對每列 HGB 候選共用已擬合的 p 和 r，計分兩個固定規則。G1 為 p × r，G2 為 p ≥ 0.5 時輸出 r，否則輸出 0。0.5 固定，僅以內驗證選 G1 或 G2。若 B 的正類迴歸子集為空、分類訓練折缺一類或 p 超出 [0,1]，該工作單元依失敗規則處理。

| 候選 | 估計器與變動參數 |
|---|---|
| R01 | RF 500 棵，max_features=1.0，min_samples_leaf=1 |
| R02 | RF 500 棵，max_features=sqrt，min_samples_leaf=2 |
| C01 | CatBoost，depth=4、iterations=300、learning_rate=0.05 |
| C02 | CatBoost，depth=6、iterations=300、learning_rate=0.05 |
| C03 | CatBoost，depth=4、iterations=600、learning_rate=0.05 |
| C04 | CatBoost，depth=6、iterations=600、learning_rate=0.05 |

RF 固定 criterion=squared_error、bootstrap=True、max_depth=None、n_jobs=1，500 棵＋Magpie 與榜單 RF-SCM/Magpie 的模型形式對照。CatBoost 固定 CPU、thread_count=1、loss_function=RMSE、l2_leaf_reg=3、use_best_model=False、allow_writing_files=False、verbose=False，使用固定 iterations 及已鎖版的其他預設。兩者最終輸出同樣取 max(0, 預測)。Dummy 平均與中位數由當次訓練標籤直接計算。RF、CatBoost 各自選內驗證最佳列，再與該外折種子的 A 依內驗證分數選出「最強直接回歸」，保留勝出家族及各家族結果供查核。[RF API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html) · [CatBoost 參數](https://catboost.ai/docs/en/references/training-parameters/common)

正式執行使用 uv 與 Python 3.12，沿用改善環境的 scikit-learn 1.9.1 及既有數值套件版本。CatBoost 固定 1.2.10，對齊 is_metal 已鎖版本。實作時建立含 CatBoost 的執行鎖檔，對照既有套件版本，先記錄 lock SHA256 再開跑。改善階段鎖檔是上表的證據。[既有 CatBoost 版本](../../matbench_expt_is_metal/environments/classifier_comparison/uv.lock)

## 內三折選模和可核對預算

工作單元為 protocol × seed × 外折，共 2 × 3 × 5 = 30。每候選在對應的內訓練集 fit，在內驗證集逐筆預測，以三折全體 MAE 的等權平均選擇。B 直接以最終能隙預測選「HGB 列 × 組合規則」。候選優先按未四捨五入的平均 MAE 排序，與最低分差 ≤ 1e−12 eV 時取候選編號先者；B 同一 HGB 列時 G1 優先，跨家族同分時 A、RF、CatBoost 依序優先。只用內訓練集擬合、只用內驗證分數選模，留存每列每折分數、選定設定和時戳。

所有 30 個單元的候選、內驗證分數、選擇與輸入雜湊先寫成唯讀 manifest，封存本機檢查點並驗證 SHA256。核對 manifest 後才以選定設定在各外訓練集重擬合，按原外測 ID 輸出一次預測。最強基準標籤也在這一步前固定。消融沿用 B 的既定配置。

| 每單元 | 內折獨立候選分數 | 內三折 fit | 外折重擬 fit 上限 |
|---|---:|---:|---:|
| A | 4 | 12 | 1 |
| B | 8（4 列 × 2 規則） | 24（4 列 × 3 折 × 2 元件） | 2 |
| RF | 2 | 6 | 1 |
| CatBoost | 4 | 12 | 1 |
| 固定 H02 與消融 | 0（共用或直接計算） | 0 | 2（H02 至多 1、全樣本回歸消融 1） |
| **合計上限** | **18** | **54** | **7** |

A、B 同用 4 列候選與共同上限，每單元最多 24 次內折 fit、2 次外折重擬 fit。A 計畫使用 12 次，B 需為兩元件使用 24 次，G1/G2 共用元件 fit。實際 fit 次數與時間分列，空出的額度不新增候選。H02 若被 A 選中，直接共用其外折 fit，並保存未截斷預測。Dummy、最強基準選擇，以及只改組合或 gate 的消融均只用已有輸出或統計量，沒有額外 fit。

計畫上限為內折 1,620、外折 210，共 **1,830 次 fit**。僅基礎設施中斷可啟用恢復額度，每單元至多 1 次已啟動 fit 重試，含重試全案硬上限 **1,860 次**。依本機檢查結果固定 **2 個 CPU worker**，每 worker 一次執行一個 fit。Intel i5-1135G7 有 4 實體核心／8 邏輯處理器，目前全數可見，RAM 23.79 GiB，查核時可用 7.90 GiB。選 2 個 worker 為長時間 RF 與其他本機工作保留核心、散熱和記憶體餘裕。開始前記錄實際可見核心及可用 RAM，排程中的 worker 上限全程固定。RF n_jobs=1、CatBoost thread_count=1，HGB 與 NumPy 的 OpenMP、BLAS thread pool 都限制為 1，各方案用同一規格。

Claude 的單 worker 測量在 2,455 筆與 3,683 筆時，R01 分別約 77 s、126 s。R01 的內折為 90 次，若 30 個單元都選 R01，再加 30 次外折，按上述時間估算串行約 3 小時。180 次內折是 R01 與 R02 的合計。並行實際加速由正式紀錄反映。每 fit 記錄 ID、開始與結束時間、fit/predict 牆鐘時間、worker 數上限與實際同時執行數，並另外報階段總牆鐘時間。比較單 fit 耗時時按並行條件分列。HGB 關閉自動早停以避免另切未按元素集合分組的驗證列，CatBoost 不給 eval_set、停用最佳輪選取與早停，RF 固定 500 棵。等預算指共同上限、核心候選與運算條件，實際計算量因元件數而異。

## 消融與診斷

以選定的 B 為共同參考，每次只改一項，沿用外折、seed、特徵與已選超參數，無新增調參。

1. **換組合規則。** G1、G2 互換，重用原 p、r。
2. **取消正值子集限制。** 將 B 的回歸器改為在全部外訓練列上擬合，其餘設定不變，保留原 p 與組合。
3. **移除分類器，只用正值回歸。** 將 p 固定為 1，直接沿用同一個正值回歸器的輸出 r。G1、G2 在 p=1 時均輸出 r，故無須重擬合或另設門檻。與原 B 的差值量化學得的零／正 gate 對誤差的影響。
4. **Oracle 診斷。** 僅以外測真值 I(gap > 0) 替換 p；固定 r 與組合。它估計已知真實零／正類別時的誤差，仍會受正值迴歸誤差影響，另表報告且排除於選模、主表排名和主要主張。

## 指標、不確定性與停止規則

主指標為 grouped 的全體 MAE，單位 eV。次指標為全體 RMSE、真零及真正能隙 MAE、各組對全體 MAE 的貢獻及近零正值（0 < gap ≤ 0.5 eV）MAE，均以原始 eV 計。RMSE 先在各折開平方再跨折平均。分組指標按真值切片並報各折筆數，某折分母為零時記為未定義，註明有效折數。零與正的誤差貢獻使用同一折的全體筆數作分母。

- 先各 seed 計算五折等權平均，再平均三個 seed；seed SD 為三個五折平均的樣本標準差，fold SD 為五個「各折三 seed 平均」的樣本標準差，兩者 ddof=1。分列 seed 與折，這三個 seed 共用同一切分。
- 配對差定義為同一外 fold、同一 seed、同一批 ID 上的 ΔMAE=B−A，再依折、seed 等權平均。報各模型及配對差的百分位 95% 區間。以 NumPy PCG64、bootstrap seed 20261205 產生 10,000 個有效重抽，取線性分位數 2.5%／97.5%。grouped 在每個外折內按元素集合有放回抽取與原折相同數目的群組。官方對照從全體元素集合有放回抽取同數群組，同一群組若跨折則沿用同一次抽取權重。每次保留群組全部列、所有 seed 及所有方案，按重抽後各折的列數算 MAE，再按原規則平均；缺任一必需外折的重抽作廢重抽。分組次指標使用相同抽樣並對分母為零的抽樣作廢；全體 RMSE 用同一加權折內重算。
- grouped 主比較的區間上界 < 0 時支持 B，區間下界 > 0 時支持 A，區間含 0 或端點等於 0 時報平手，未取得完整配對時報未能判定。平手代表在本設計的誤差範圍內未分勝負。官方結果、各組與消融為次要或診斷證據。
- 事前驗證資料雜湊、切分互斥、類別與覆蓋。環境不符、輸入或預測不合法、候選有缺、OOM 或程式錯誤時先停止該單元並記錄原因，不用其餘候選替代。只有外部中斷可依恢復額度重試同設定。額度用完仍有缺漏，該 protocol 不出主結論；保留已完成與失敗紀錄且標明覆蓋。結果高低、初步贏輸或盤中外測數字不構成停止條件。

## 本機執行、檢查點、驗算及修訂

- 在本機以單一排程器啟動 2 個 worker，按 run ID 隔離於 runs/<run-id>/。每個 fit 啟動前先登記 fit ID、嘗試序號、分片與設定。分片按 protocol、seed、外折劃分，worker 產物寫入獨立暫存路徑。每個成功 fit 保存後續步驟所需資料，包含可重用的預測或模型、執行紀錄與收據，逐檔雜湊後以同磁碟原子更名發佈。分片結束、內驗證封存及執行結束時寫入帶 SHA256 清單的本機快照，保留最近有效快照與完成收據。
- 續跑或合併時核對 protocol、程式、執行鎖檔、輸入、fit 身分及逐檔 SHA256。相同 fit 的逐位元相同收據只採計一次，不一致則停止並保留證據。從已通過檢查的 fit 接續，已啟動但無可用收據的 fit 依恢復額度處理。分片互不覆寫。此流程沿用既有分片與合併的證據核對方式。[Issue #3 合併流程](../../matbench_expt_is_metal/src/grouped_classifier/merge_checkpoints.py)
- 本機檢查點用於程序中斷後續跑。同磁碟快照也能回復部分寫入，但無法防止磁碟故障。Google Drive 或外部位置的複本為選用的異地備份，依使用者指定位置另行設定，本次規格只要求本機檢查點與階段快照。
- 在外測前封存內驗證 manifest。正式執行完成後驗本機快照與產物 SHA256，再由不匯入訓練程式的本機 verifier 重讀官方真值與切分，檢查逐外折 ID、覆蓋、p/r 規則、有限值及重算指標與配對差。保留逐筆 OOF、所有候選分數、預算與重試明細、來源和輸出雜湊。乾淨環境端到端重現需照同一鎖版與計畫，外測的重現只用既已凍結的設定作驗算。
- 報告主表分基準、文獻重現、延伸，列驗證、測試、相對差值與不確定性。Zhuo 作者切分及 Matbench 移植、RF-SCM/Magpie 榜單參考分列，缺的驗證數字標「未報」。交付方法圖、帶單位的結果圖、消融與失敗案例、限制和 AI 揭露。[課程要求](../../README.md#課程期末專題要求)
- 核准前的修訂保留版本與理由。核准後至外測前若有必要更動，需保留前後檔案、雜湊、理由、內驗證接觸範圍及受影響結果，重新取得核准並明列預算。首次開外測後凍結本 protocol 的候選、資料、指標、規則與結論門檻。發現缺陷時標記受影響結果，保留證據，任何後續修正以獨立版本記錄，原結果不覆寫。

### 修訂紀錄

2026-12-05｜第 2 版。依使用者指示改用本機 CPU，參照核心、RAM 與 RF 計時固定 2 個單執行緒 worker；將消融 3 定義為移除分類器，直接量測學得的 gate；改採本機分片檢查點與階段快照。此修訂發生在候選搜尋與新外測之前，1,830／1,860 次 fit 上限沿用。Claude 的 RF／HGB 計時僅供執行規劃，未納入選模。第 1 版 SHA256 為 89ed6f654e68dd3c83c0b87de3cb1709e7f57be4e6b2e7261b1bc7b7b36461a0。[第 1 版原文](issue10_protocol_v1.md)
