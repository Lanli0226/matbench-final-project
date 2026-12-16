# 實驗能隙 hurdle 的切分穩健性、門檻優化與 TabPFN 等預算基準｜事前規格

第 1 版，對應 [#12](https://github.com/Lanli0226/matbench/issues/12)。Codex 審查後經使用者核准（2026-12-05）。本檔 SHA256 寫入執行程式 [`robustness.py`](../src/robustness.py) 後才開始任何真實標籤 fit；manifest 另記切分檔、鎖檔與 Git revision。承接 [#10 結果](issue10_results.md) 與 [#10 protocol v3](issue10_protocol.md)；本檔未寫明處沿用 v3。依 [PHYS 5910 課程期末專題要求](../../README.md#課程期末專題要求) 設定。

## 研究問題與主要比較

#10 在單一 grouped 切分（split seed 5910）顯示 hurdle B 比直接回歸 A 低 0.077 eV。本輪回答三件事：

1. **主要比較。** 在三組新的元素集合分派上，B 是否比「內驗證從 A／T 選出的直接回歸 S」的全體 MAE 低？A 為 HGB，T 為 TabPFN 回歸；R01、C04 不參與競選。主張為合併三組切分的配對 ΔMAE（B − S）< 0 eV。
2. **次要：穩健性。** B − A 在每組新切分各自的方向與區間。
3. **次要：優化與強基準細項。** 可選門檻的 B′ 相對 B；TabPFN hurdle（TB）相對 T 與 B；B 相對 T。

只有主要比較用於結論門檻；次要與消融報區間與方向，不另作顯著性宣稱。

## 資料、新切分與已看過的結果

資料、Magpie 132 欄特徵與元素集合鍵沿用 #10 凍結輸入（`features.npz` 13bb6d1b…，原始資料 783e7d14…）。

- **新切分。** split seed 5913、5914、5915。現有 `partitions()` 把 random_state 寫死為 5910，實作時改為顯式傳入 seed（外五折與內三折都用該 split seed），並驗證三份切分彼此不同、也不同於 5910。各以同一函式產生 grouped 外五折（StratifiedGroupKFold，依 gap > 0 分層、元素集合分組）與每個外訓練折內的 grouped 內三折，寫入 [`runs/robustness-splits/splits_robustness.json`](../runs/robustness-splits/splits_robustness.json)，SHA256 `5ea081b50ed8c8b4f22b34e956394cdf9c8b890ae6d55b569e8ed22e383781e7`。產生時已驗證覆蓋、群組互斥、兩類皆在、三份切分與 5910 彼此相異；每個外測折 920–921 筆、430–431 筆正值，與 5910 任一外測折的列重疊最多 21–24%（[split_audit.csv](../runs/robustness-splits/split_audit.csv)）。
- **工作單元。** 3 切分 × 5 外折 = 15。模型 seed 固定為 5910，不隨切分改變，避免跨切分差異混入模型亂數：HGB 在 `early_stopping=False` 下無隨機性（#10 三個 seed 預測相同），TabPFN 以 `random_state=5910`。
- **揭露。** B′ 的設計與 TabPFN 的加入，是在看過 #10 兩組外測（grouped 5910、官方五折）後決定的。新切分重用同一批 4,604 筆、3,705 組元素集合，只是重新分派，因此本輪是**穩健性分析**，不是獨立外部測試。5910 切分與官方五折不再用於任何選模或比較。

## 方法與候選

| 代號 | 主機 | 定義 | 內驗證候選 |
|---|---|---|---|
| A | myLinux CPU | HGB 直接回歸，同 #10 | H01–H04（4） |
| B | myLinux CPU | HGB hurdle，同 #10，規則 {G1, G2@0.5} | 4 列 × 2 規則 = 8 |
| B′ | myLinux CPU | 固定 B 選出的 HGB 列，共用其 p、r；只在規則 G1、G2@τ（τ ∈ {0.3, 0.4, 0.5, 0.6, 0.7}）、G3@δ 中選 | 8 規則 |
| T | Colab GPU | TabPFN 回歸，直接預測 gap，輸出取 max(0, ·) | T01–T04（4） |
| TB | Colab GPU（延伸；T 完成後由使用者評估是否執行） | TabPFN 分類 p＋只在正值列擬合的 TabPFN 回歸 r，規則 {G1, G2@0.5} | 4 列 × 2 規則 = 8 |
| R01、C04 | myLinux CPU | #10 選定的 RF 與 CatBoost 固定設定，只作歷史參考 | 無（不調參） |

- **G3@δ（灰區）。** p ≥ 0.5 + δ 時輸出 r；p ≤ 0.5 − δ 時輸出 0；其間輸出 p·r。δ ∈ {0.1, 0.2}。
- **B′ 同分規則。** 平均內驗證 MAE 差 ≤ 1e−12 eV 時，依序優先 G2@0.5、G1、|τ − 0.5| 較小者（等距時 τ 較小者）、δ 較小者，即 G2@0.5、G1、G2@0.4、G2@0.6、G2@0.3、G2@0.7、G3@0.1、G3@0.2。B′ 只換組合規則，內外折都不新增 fit。
- **TabPFN 設定。** 沿用 #4 鎖定的 `tabpfn==10.2.0`、`ModelVersion.V3_5`；分類與回歸共用權重 `tabpfn-v3.5-20260909.safetensors`，預期 SHA256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`，第一次 fit 前與每次 fit 核對。T01–T04 依序為 `n_estimators` = 4、8、16、32；TB 的 p 與 r 共用同一列。其餘沿用 #4 已驗證值：`device='cuda'`、`inference_precision=torch.float32`、`fit_mode='fit_preprocessors'`、`memory_saving_mode=True`、`enable_torch_compile=False`、`n_preprocessing_jobs=1`；不傳已棄用的 `auto_scale_n_estimators`。回歸以預設 `predict()`（`output_type='mean'`）輸出，分類取 `predict_proba` 的正類欄。GPU 環境鎖檔 [`environments/tabpfn/uv.lock`](../environments/tabpfn/uv.lock)，SHA256 `e0c4b4d6ab4985435d5b3d3f9dea21f5324fae5fdd4469ddcbed8ae4cd3afb3f`，與 #4 鎖檔共有的 79 個套件版本完全相同；CPU 沿用 #10 鎖檔（73b3548c…）。
- **pilot 與網格凍結。** 正式 fit 前以合成標籤、最大訓練折尺寸，分別量 T、TB 分類與正值回歸在 n_estimators=32 的 fit＋predict 時間與 VRAM；pilot 不使用真實標籤，不計入預算。若 32 使 GPU 預算不可行，改為 4／8／12／16，並在任何真實 fit 前修訂本檔、重新核准。
- **S 的選擇。** 每單元比較 A 與 T 選定設定的內驗證 MAE，取較低者；同分取 A。

## 等搜尋預算定義

本輪的「等預算」限定為**搜尋預算**：輸入與選模條件相同，計算量不同。講義第 5 頁的同預算要求在此以候選數與選模機會對齊，運算量分列不比：

- 相同的 Magpie 132 欄、相同的訓練列、同一份 `splits_robustness.json`（以 SHA256 核對）、同樣的內三折與同樣的選模規則。
- 候選數相同：直接回歸 A 與 T 各 4 個；hurdle B 與 TB 各 4 列 × 2 規則。B′ 的額外規則不需要 fit，另外報告。
- TabPFN 的預訓練成本不計入，與 HGB 從零擬合不可比。分列每單元 fit 數、推論次數、ensemble 成員數、CPU 與 GPU 牆鐘時間，不加總比較。

| 每單元 fit 數 | 內三折 | 外折重擬 |
|---|---:|---:|
| CPU：A | 12 | 1 |
| CPU：B／B′（clf＋pos） | 24 | 2 |
| CPU：消融 2（回歸器用全部列） | 0 | 1 |
| CPU：R01、C04 | 0 | 2 |
| **CPU 小計 × 15 單元** | **540** | **90** |
| GPU：T | 12 | 1 |
| GPU：TB（clf＋pos） | 24 | 2 |
| **GPU 小計 × 15 單元** | **540**（T 180＋TB 360） | **45**（T 15＋TB 30） |

CPU 上限 630 次；GPU 核心（T）195 次，TB 延伸 390 次。沿用 v3 每單元至多 1 次已啟動 fit 重試：CPU 硬上限 645，T 硬上限 210，TB 硬上限 405。GPU 乾淨重跑（見下）另計 65 次。消融 1（換規則）、3（p = 1）、4（oracle）只用既有輸出。CPU 執行條件同 #10（myLinux test，`taskset -c 0,2,4,6`，4 個單執行緒 worker）。

## 封存順序

1. 產生並 commit 新切分檔與其 SHA256。
2. 兩台主機各自跑完內三折，只輸出內驗證預測與收據。myLinux 的內折快照拉回 Windows；Colab 的內折結果寫入 Drive、讀回 SHA256 後下載到 Windows。
3. Windows 由兩邊完整的內折 OOF 獨立重算 A、B、B′、T 的選擇與每單元的 S，寫成唯讀 `selection_combined.json`，內含 15 單元的設定、兩份內折快照、本規格、切分檔、環境鎖檔與 TabPFN 權重的 SHA256。
4. 兩台主機的外折重擬都必須以 `--sealed-sha` 核對同一份 `selection_combined.json`；缺件或只帶本機封存時拒跑。外折只輸出預測與收據；外測真值的 join、oracle、全部指標只在 Windows 的 summarize 計算一次。
5. TB 為延伸：若 T 完成後 GPU 時間仍足夠，TB 的內折另行封存為 `selection_tb.json` 後才跑外折，不影響主要比較。
6. **GPU 缺件。** 若 T 未在 15 個單元全部完成內折，主要比較 B − S 記為「未能判定」，改報全 15 單元的 B − A；不允許部分單元用 T、部分降級，也不在看過任何外測後更換比較對象。

## Colab GPU 執行

- 沿用 #4 的 Colab 流程：使用者授權 Drive；T4，可用顯存 ≥ 12 GiB；每 5 分鐘、每階段完成與中斷時備份到 Drive 並讀回 SHA256；結果 ZIP 下載到 Windows 由 verifier 驗算後匯入。
- TabPFN 版本鎖在執行環境的 `uv.lock`；**回歸器**與分類器的權重檔在第一次 fit 前記錄檔名與 SHA256，之後逐 fit 核對（#4 只固定了分類器權重）。
- 權杖從 Colab secrets 讀取，只用於下載官方權重；不寫入程式、紀錄、備份或 ZIP。推論只在本地 T4 執行，不使用 PriorLabs 遠端 API。
- 不承諾單一 runtime：#4 分類實測平均約 23.6 秒／fit，T 的 195 次粗估 1.3–2 小時，TB 的 390 次另需 2.5–4 小時。依 pilot 結果按「階段 × 切分」切成可續跑分片，每個 runtime 預留備份、載入與等待 Windows 封存的時間；不減少候選。
- 若無 T4 或連續兩個 runtime 失敗，依「GPU 缺件」規則處理，不以 CPU 或其他模型代替。

## 指標與統計

主指標為全體 MAE（eV）；次指標同 #10（RMSE、真零／真正／近零正值 MAE、零與正的誤差貢獻）。

- **彙總。** 每個切分先平均五折，再平均三個切分。報 split SD（三個切分平均的樣本標準差，ddof=1），以及每個切分內的 fold SD。
- **合併區間（主要比較用）。** 每次重抽對全部 3,705 組元素集合做一次多項抽樣，同一組的權重同時套用到三個切分中它所在的外測折。以加權 MAE 重算每折，再按原規則平均。缺任一外折的抽樣作廢重抽。PCG64，seed 20261206，10,000 次有效抽樣，取線性分位數 2.5%／97.5%。
- **個別切分區間（穩健性用）。** 同 #10 grouped 規則，在每個外折內依元素集合重抽；三個切分各用自己的串流，由同一個 seed 依切分順序產生。
- **區間的解讀。** 合併區間以固定的切分、已訓練模型與已選定 S 為條件，只涵蓋元素集合重抽的變異，不含重訓、重新選模或換切分的變異；因此並列三個切分各自的 ΔMAE、區間、範圍與 split SD。
- **判定。** 主要比較的合併區間上界 < 0 判 B 較佳，下界 > 0 判 S 較佳，否則平手。「B 相對 A 穩定」定義為三個切分的 B − A 區間上界都 < 0；若方向不一致，報告中把 #10 的主張收窄為「在原切分上成立」。
- **B′ 採用條件。** 只有當 B′ − B 的合併區間上界 < 0 時，才稱門檻優化有效；區間含 0 報平手、下界 > 0 報 B′ 較差，兩者都維持各單元原本 B 選出的規則。

## 驗算與重現

- verifier（不 import 訓練程式）擴充為支援多切分：核對新切分檔、兩份封存選擇與 S 的重算、外測 ID、p／r 依規則重建 B、B′、TB，重算全部指標、配對差與主要合併區間；同時獨立重算各切分的 B − A 區間。
- **CPU 乾淨重跑。** 同 #10，在 myLinux 新目錄與全新 venv 重跑，要求預測 SHA256 完全相同。
- **GPU 重現。** GPU 預測不保證位元相同。在新的 runtime 重跑 split 5913 的 T 完整 inner 與 outer（65 fits）；要求選擇相同，逐筆預測最大絕對差 ≤ 1e−3 eV，單元 MAE 差 ≤ 1e−4 eV。超出容差時照實報告，不覆寫原結果。
- 失敗與停止規則、檢查點、15 分鐘拉回備份、myLinux 帳號限制與憑證排除均沿用 v3。

## 修訂紀錄

2026-12-05｜第 1 版。使用者核准；TB 待 T 完成後由使用者評估。凍結前補上：新切分檔 SHA256 與檢查摘要、B′ 同分的完整順序、TabPFN 推論設定與 GPU 鎖檔。CPU 流程已在 Windows 以合成標籤 smoke 通過（540 inner、選擇封存、錯誤 SHA 拒開外折、81 outer），未做任何真實標籤 fit。

2026-12-05｜第 1 版草稿，納入 Codex 審查：合併區間解讀限縮；改稱等搜尋預算並分列運算量；固定 TabPFN 3.5 共用權重 SHA、推論設定與 pilot 網格凍結；兩主機外折一律核對 Windows 的合併封存；GPU 缺件規則；B′ 固定 B 的 HGB 列以維持 630 fits；重試額度依 v3 每單元一次；切分 seed 顯式傳入；TB 改為延伸、模型 seed 固定 5910。
