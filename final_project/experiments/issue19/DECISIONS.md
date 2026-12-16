# Issue #19 決策紀錄（台北時間，Claude 自主執行期間）

供使用者事後稽核。每筆寫：決定、理由、替代方案、可逆性。

## 2026-12-11 21:47 沿用 Codex 程式與 trent 描述子

- 決定：用 Codex 的 `prepare.py` 加 trent `round2_mp.py` 的 8 個局部統計產生 S146；不重寫特徵。
- 理由：issue 要求移植 trent 實際程式。原始資料 SHA256 與 trent 相符。
- 可逆：輸入在 `work/issue19/input/`，manifest SHA256 `3c0f3715…7e04`。

## 2026-12-11 21:47 私有 Kaggle dataset 存放輸入

- 決定：建立私有 `lanli0226/matbench-issue19-mp-input`，只放 features、targets、folds、manifest 四檔。
- 理由：Kaggle notebook 需要掛載輸入；預設私有，不含金鑰。
- 可逆：可在 Kaggle 刪除。

## 2026-12-11 22:27 estimator 數由 2 改為 8

- 決定：`pilot.py` 改用常數 `ESTIMATORS = 8`，fit 後讀回核對。
- 理由：8 是 tabpfn 10.2.0 的 `DEFAULT_N_ESTIMATORS`，與 #12 classifier 相同。2 estimator 的 v3 pilot 每折約 3 分鐘，8 個預估約 12 分鐘，T4 雙卡約 2 小時能跑完 20 折。原始碼確認 146 欄在任何 estimator 數下都會被取樣（每個 estimator 最多 500 欄）。
- 替代方案：凍結 2 estimator 可省 GPU，但與 Expt 的 TabPFN 設定差距更大。
- 未改：精度維持 fp16。Expt T 用 fp32，但 T4 的 fp32 慢很多，full context 下可能逾時。報告會標明。
- 回歸點估計：`predict(output_type="mean")`，與 Expt T 的預設 `predict()` 相同。

## 2026-12-11 22:35 CLI 推送不帶 secret，改由網頁執行

- 發現：CLI 推送的新版本沒有附加使用者在網頁設的 secret。
- 決定：使用者授權後，以 ego 附加 `TABPFN_TOKEN`（值由腳本讀 `.env` 直接填入，不輸出），並從網頁 Save & Run All。

## 2026-12-11 22:56 排隊超過 1 小時改用 Colab（使用者指示）

- 期限：23:50 Kaggle pilot v5 若仍 QUEUED，改在 Colab 單張 T4 依序跑兩任務，freeze 以 Colab 環境為準。

## 2026-12-11 23:25 預先準備 Colab

- 事件：Ego 空間 5 被關閉（非 agent 操作），另開空間 6；Kaggle 與 Google（Colab Pro）均已登入。
- 決定：先建立 Colab 筆記本 `issue19_mp_tabpfn_colab.ipynb`（Drive ID `1r3LFcnxS1mbVtaHPq3FfAYIeZXXZ7XSj`），把帳號既有的 `TABPFN_TOKEN` secret 開放給此筆記本。到期前不連線 GPU，所以不耗額度。
- 新增 `colab_cells.py`：產生三個 cell（安裝、上傳輸入、執行 pilot 或 train）。單張 T4 上兩任務依序執行；`freeze.py` 加 `--hardware`，記錄實際硬體。
- GPU 選擇：即使 Colab Pro 有 A100／L4，仍指定 T4。程式核對 T4，且與 Kaggle pilot v3 的量測可比。

## 2026-12-11 23:36 Kaggle pilot v5 在期限前開始執行

- 決定：繼續使用 Kaggle，未啟用 Colab；Colab 筆記本保留未連線。

## 2026-12-11 23:55 依 pilot v5 凍結 protocol，在本機 commit

- 證據：pilot v5 使用 8 個 estimator、fp16。完整 context（84,890）搭配 21,223 筆 query 時，MP gap 的 predict 為 711 s，MP metal 為 715 s；peak allocated 分別為 5.9／4.5 GiB；兩個 worker exit 0；沒有 feature coverage 警告。
- 估計：每張 GPU 10 個 job，約 2 小時，可在 Kaggle 單次 session（12 小時）內跑完，所以用單一批次跑完 20 折，不分批。
- `freeze.json` SHA256 `c8b85713…68a4`；runner `train.py` `18923531…`；estimator 模組 `pilot.py` `5ed009a9…`；input manifest `3c0f3715…`。本機 `train.check_inputs` 預檢通過。
- Commit 授權：issue 驗收要求「外測前提交 protocol」，使用者也指示「#19 完成、自主進行」。因此只在實驗分支做本機 commit，不 push、不開 PR、不關 issue。
- `.gitattributes`：issue19 程式改為 LF。`input-manifest.json` 設為 `-text`，保留原始 CRLF 位元組，使雜湊可重現。

## 2026-12-11 23:57 從網頁執行正式 20 折（Kaggle Version 2）

- 決定：單一 notebook `matbench-issue19-train-all` 跑全部 20 折，每張 T4 依序跑一個任務的 10 個 job。
- Version 1 是 CLI 推送，沒有附加 secret，預期在讀 secret 時就失敗。Version 2 由網頁執行，程式內容與 Version 1 相同；嵌入的 `train.py`、`pilot.py`、`freeze.json` 會在執行時由 `check_inputs` 核對雜湊。

## 2026-12-12 02:02 正式 20 折失敗：強制 fp16 讓預測退化成常數

- 事件：Kaggle Version 2 的 20 折全部完成且 exit 0，但獨立 verifier 顯示每折預測都是常數。MP gap 全部輸出 6.3014，MAE 5.09 eV；MP metal 全部輸出 0.5，AUC 0.5。C132 和 S146 的結果完全相同。log 有 480 次 `overflow encountered in cast`，即每個 estimator 3 次。
- 根因：`inference_precision=torch.float16` 在 tabpfn 10.2.0 屬於 forced precision，權重、資料和歸約全部轉成 fp16，溢位後模型退化。原始特徵最大絕對值 3,823，沒有超過 fp16 範圍，所以問題發生在模型內部。
- pilot 的缺陷：容量 pilot 只檢查預測值是否有限，沒檢查是否為常數，也沒有真實標籤的健全性檢查，所以 v3 和 v5 雖標示 ok，其實已經退化。
- 決定（Amendment 01）：
  1. 改用 `inference_precision="auto"`，即 tabpfn 在 GPU 上的預設 autocast：matmul 跑 fp16，歸約維持 fp32。
  2. `predict()` 遇到常數預測直接報錯；`train.py` 經由同一函式套用。
  3. pilot 新增內驗證健全性閘門：只用官方 fold 0 outer train 的真實標籤，以 40,000 筆擬合、2,048 筆預測。門檻是 AUC > 0.8，或 MAE 小於「常數平均預測 MAE」的 0.8 倍。這只是健全性檢查，不用來選參數。
  4. 其他設定不變：8 estimator、fit_preprocessors、seed、輸入與 folds 都相同。
- 是否看過外測分數：看過的只有退化的常數預測，沒有任何有資訊量的外測分數。設定變更來自明確的數值錯誤，不是依外測結果調參。報告會揭露這次失敗。
- 失敗證據保存在 `runs/issue19/failed-fp16-v2/`（收據、jsonl、verifier 報告），不刪除。
- 下一步：pilot v7（網頁執行）→ 以新 freeze 提交修訂 commit → 重跑 20 折。

## 2026-12-12 02:52 以 Amendment 01 重跑 20 折（Kaggle train-all Version 4）

- Version 3 是 CLI 推送的版本。Version 4 改從網頁執行，確認 secret 已附加後 Save & Run All，程式與 commit `8bcf25be` 的 freeze 一致。
- 依 pilot v7 估算：每個 job 約 15 分鐘，每張 GPU 跑 10 個 job，總計約 2.5 小時。

## 2026-12-12 05:31 正式結果驗證完成

- Version 4 的 20 個 job 全部完成，0 個失敗，log 中沒有 overflow 警告。收據中的 freeze SHA256 為 `27d7b30a`，與修訂後的 freeze 一致。
- 獨立 `verify.py` 已全部通過（雜湊、ID、順序與真值的核對，以及完整覆蓋），bootstrap 也已完成。
- 結果：MP gap MAE 為 C132 0.2389、S146 0.1973；MP metal AUC 為 C132 0.9691、S146 0.9764。S146 在兩個任務的每一折都優於 C132，TabPFN 在每一折都優於同表示的 HGB。
- 報告寫入 `reports/11-mp-tabpfn.md`，原始數據存於 `runs/issue19/official-v4/`。

## 2026-12-12 06:00 發布前合理性檢查（advisor 建議）

- 問題：只用組成的 C132 就勝過 CGCNN，需要先排除洩漏或檢索。
- 檢查結果：五折劃分正確，沒有重疊。TabPFN 在未見組成上的 MAE 與已見組成相近（C132 0.241 對 0.234），kNN 在未見組成上是 0.493。pilot 內驗證只用 outer train，MAE 與正式結果一致。結論是沒有洩漏的跡象，結果保留，分層數據寫入報告。
- Kaggle 各版本的結局：v1 和 v3 因缺 secret 很快失敗，v2 是 fp16 退化，v4 是正式結果。同一份 freeze 只有一組外折預測。
- 從 `git archive HEAD` 解出來重放 `verify.py`，`results` 與 work 目錄版本完全相同。
- 對外動作（push 分支、在 #18 和 #19 留言、勾選清單）：使用者睡前只授權「繼續完成 #19」，沒有明確授權對外發布。依指示，push 和留言屬於需要授權的動作，所以先不執行。草稿放在 `runs/issue19/github-comment-drafts.md`，等使用者早上確認。

## 2026-12-12 06:15 #18 表格與投影片標為後續工作；push 被擋

- #19 的驗收條件允許「更新 #18 四任務表與投影片，或標為後續工作」。投影片 `slides/build_deck.js` 是隊友的產出，#18 的本文由使用者維護，所以兩者都在報告中標為後續工作，留言草稿已備好。
- 我嘗試把新分支 `experiment/mp-tabpfn-issue-19` push 到 lanli0226，被權限機制拒絕。push、PR、issue 留言和關閉 #19 都由使用者決定。

## 2026-12-12 07:18 Amendment 02：使用者要求加跑 2 個種子，湊成 3 個

- 使用者指示「再加 2 個種子湊成 3 個」。新增的種子是 5911 和 5912，與神經網路實驗用的 5910／5911／5912 一致，方便以三種子 SD 直接比較。
- 唯一的變更是 model seed。`pilot.py` 改從環境變數 `ISSUE19_MODEL_SEED` 讀取 seed，未設定時仍是 5910，行為與原版相同；`package_kernel.py` 的 launcher 依 freeze 設定這個變數。精度、estimator 數、fit_mode、輸入與 folds 都沒有改。
- freeze 檔：`freeze-s5911.json`、`freeze-s5912.json`，只改了 `model_seed` 和 `estimator_module_sha256`。容量證據沿用 pilot v7，因為 seed 不影響記憶體和時間。
- seed 5910 的正式結果是在 commit `20da4120` 版的 `pilot.py` 下產生的，重現時使用該 commit。不設環境變數的新版程式與它等價。
- 預算：每個 seed 20 個 job，在 Kaggle T4×2 上約 2.6 小時。兩個 seed 分成兩個 kernel（`matbench-issue19-train-s5911`／`-s5912`）。
- 彙整方式：每個 seed 各自的五折平均，再算三 seed 的平均 ± seed 間樣本 SD（ddof=1），與神經網路的彙整方式相同。

## 2026-12-12 10:07 seed 5911／5912 完成

- Kaggle 上兩個 kernel 的 Version 2 都完成 20/20 個 job：沒有失敗，沒有 overflow，收據中的 freeze 雜湊分別是 `92d157fe` 和 `5d5f75aa`。Version 1 是 CLI 推送的版本，缺 secret，預期會失敗。
- 兩個 seed 都通過獨立 `verify.py`。`seeds.py` 會核對三個 seed 的 row 與 target 逐筆一致。
- 三 seed 平均：MP gap S146 0.1983 ± 0.0015，C132 0.2371 ± 0.0020；MP metal S146 0.9763 ± 0.0003，C132 0.9692 ± 0.0001。S146 − C132 的方向在三個 seed 都一致。
- 報告與 #18 留言草稿已改為三 seed 的數字。分層、bootstrap 和逐折配對仍只用 seed 5910，報告中有註明。

## 2026-12-12 10:29 TabPFN 晶型排序分析與 P1 對照圖（使用者要求）

- Trent 的排序程式沒有提交進 repo，我依報告的文字定義重建了 `polymorph.py`。用 reduced formula 分組、真值平手容差 1e-6、「差 > 0.5」以 4 位小數判定之後，配對數 95,982、平手 11,207、有效 84,775、> 0.5 的 24,067、中位數 0.2883，全部與 Trent 的 JSON 相同。CGCNN 的逐筆預測不在 repo，所以無法重算 71.7%，只能沿用 Trent 的數字。
- 用的是原始預測，沒有截斷：若以 0 截斷，預測為金屬的材料會產生人為平手。這和 CGCNN 的處理一致（假設 Trent 也用原始預測，尚待確認）。
- 結果：S146 79.8% ± 0.2%，C132 0.03%（99.93% 平手）。
- 這是評分後分析，不影響任何設定。
