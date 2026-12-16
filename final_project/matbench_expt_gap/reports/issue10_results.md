# Issue #10 結果：兩階段（hurdle）模型在未見元素集合上降低實驗能隙 MAE

**一句話主張。** 以同一份 Magpie 特徵、同一個 HistGradientBoosting 家族與同一份候選表，先判斷 `gap > 0` 再預測正能隙的 B，在元素集合互斥的外測上，全體 MAE 比直接回歸 A 低 **0.077 eV**（95% 區間 −0.093 至 −0.060 eV），依事前規則判為 **B 較佳**。官方五折對照得到同方向結果（−0.072 eV，區間 −0.087 至 −0.057）。

規格：[protocol v3](issue10_protocol.md)（SHA256 `431bc3d2…9e7`，開跑前 commit `ba485c4`）。改善階段證據：[issue10_improvement.md](issue10_improvement.md)。逐筆資料與摘要：[`runs/myLinux-real-20261205/run/`](../runs/myLinux-real-20261205/run/)。

## 執行與驗算

| 項目 | 內容 |
|---|---|
| 執行主機 | myLinux（WSL2），帳號 test，Intel i7-14700K，`taskset -c 0,2,4,6`（4 個不同實體核心），4 worker，每 fit 單執行緒（threadpool 實測 OpenMP／OpenBLAS 皆 1） |
| 環境 | Python 3.12.3；numpy 2.5.4、pandas 2.3.3、scikit-learn 1.9.1、scipy 1.18.1、CatBoost 1.2.10；鎖檔 [`environments/experiment/uv.lock`](../environments/experiment/uv.lock)（SHA256 `73b3548c…26bc`）。主機無外網，以本機依鎖檔 hash 下載的 wheel 離線安裝（`pip --require-hashes`） |
| 程式 | commit `7a23041`：[`experiment.py`](../src/experiment.py)、[`summarize.py`](../src/summarize.py)、獨立 [`verify_experiment.py`](../src/verify_experiment.py)、[`figures.py`](../src/figures.py) |
| fit 數 | 內驗證 1,620、外測 171，共 1,791 次嘗試、0 次重試（上限 1,830／1,860） |
| 時間 | 內驗證牆鐘 13.6 分鐘，外測 5.2 分鐘；單次 fit 平均：R01 內折 21.6 s、外折 35.1 s，C04 3.3 s，HGB 0.2–1.1 s |
| 封存 | 內驗證完成後 `selection.json`（SHA256 `c2142cc5…bf0e`）設唯讀，整包拉回 Windows 核對 SHA256（`df761d0d…58f0`）後才以 `outer --sealed-sha` 開外測一次 |
| 驗算 | `verify_experiment.py`（不匯入執行程式）：輸入 hash、全部 1,791 份收據與預測檔 hash、fit 預算、30 單元選模由內折預測重算一致、外測 ID 恰為各外折、預測有限、p ∈ [0,1]、由 p／r 依紀錄規則重建 B；13 個方法（含 Dummy、消融）× 7 個指標逐折重算；所有方法與 7 組配對差的平均、seed SD、fold SD；主要 bootstrap 區間獨立重算一致。輸出 [`verification.json`](../runs/myLinux-real-20261205/run/verification.json)（輸入與輸出檔 SHA256） |
| 乾淨環境重跑 | 2026-12-05 於 myLinux 新目錄 `replay-20261205`：全新 venv（同一批 hash 鎖定 wheel）、同一輸入與程式，從資料到 inner、outer、summarize 完整重跑（未載入任何先前產物）。30 單元選模完全相同；1,791 個 fit 的預測檔 SHA256 全部相同；`fold_metrics.csv` 位元相同；`summary.json` 除記錄的 selection SHA 外完全相同；`outer_predictions.csv.gz` 解壓後相同（僅 gzip 標頭時間不同）。`selection.json` 的 SHA 不同，只因內含的收據雜湊記錄了各 fit 的時戳與 PID。新版 verifier 對重跑結果亦通過 |
| 前置測試 | 合成標籤 smoke 在 Windows 與 myLinux 各跑完整流程，兩平台選模與分數完全相同；竄改一筆預測，verifier 會拒絕 |

## 主表（外測 MAE，eV；3 seeds × 5 折；± 為 seed SD／fold SD，ddof=1；[ ] 為元素集合 bootstrap 95% 區間）

內驗證 MAE 是選定設定在內三折的平均（grouped／official），用來選模；外測只在封存後開一次。

| 層 | 方法 | 內驗證 MAE（grouped／official） | grouped 外測 MAE | official 外測 MAE |
|---|---|---:|---:|---:|
| 基準 | Dummy 中位數 | — | 0.976 [0.928, 1.024] | 0.976 [0.927, 1.025] |
| 基準 | 首輪 HGB（H02 固定，未截斷） | 未用於選模 | 0.451 ± 0／0.004 | **0.4362** ± 0／0.027 |
| 基準 | RF 500 棵（調參，全選 R01） | 0.494／0.481 | 0.466 ± 0.001／0.008 [0.444, 0.488] | 0.446 ± 0.000／0.020 |
| 基準 | CatBoost（調參，全選 C04） | 0.475／0.463 | 0.455 ± 0.003／0.004 [0.434, 0.476] | 0.445 ± 0.002／0.028 |
| 基準 | **A 直接回歸 HGB**（最強直接回歸，30/30 單元勝出） | 0.465／0.453 | **0.441** ± 0／0.003 [0.420, 0.463] | 0.428 ± 0／0.028 [0.407, 0.451] |
| 本組延伸 | **B hurdle HGB** | 0.387／0.375 | **0.364** ± 0／0.017 [0.341, 0.389] | **0.357** ± 0／0.036 [0.332, 0.383] |
| 配對差 | **B − A** | −0.078／−0.079 | **−0.077** ± 0／0.017 [−0.093, −0.060] → B 較佳 | −0.072 ± 0／0.023 [−0.087, −0.057] → B 較佳 |

論文重現與榜單參考（原文數字、本組數字、差異原因）：

| 來源 | 原文數字 | 本組數字 | 差異與原因 |
|---|---|---|---|
| Zhuo 2018 作者切分（SVC＋SVR，作者 2022 公開版本，[round2-zhuo](../../reports/round2-zhuo.md)） | 分類 accuracy 0.92；正值回歸 RMSE 0.45 eV、R² 0.90（補充表 S2） | 0.8963；0.4409 eV、0.9013 | 回歸重現；分類低 2.4 個百分點，作者公開切分是否等同論文未確認，原因未知 |
| Zhuo 方法移植到 Matbench 官方五折（固定參數） | 無（論文未報 Matbench） | 全體 MAE 0.3969 eV | 與本組 B（官方 0.357）設定不同：SVC/SVR＋作者 136 特徵、輸出四捨五入至 0.01 eV、單一 seed；未在本 protocol 下重跑，僅作參考 |
| RF-SCM/Magpie（Matbench 榜單） | 0.4461 eV | 調參 RF 0.4462 eV | 幾乎相同；榜單另有 DataCleaner 缺值處理，本組用固定元素表填補 |

- **重現檢查。** official 的 H02 未截斷預測重現首輪 HGB 的 0.4362 eV；調參 RF 0.4462 與榜單 RF-SCM/Magpie 0.4461 只差 0.0001 eV（榜單 RF 另有缺值處理，模型形式相同）。
- **seed SD 為 0 的原因。** HGB 在 `early_stopping=False` 下沒有隨機抽樣，A、B 與其消融在三個 seed 完全相同；seed 只影響 RF 與 CatBoost。主要不確定性來自 fold 與元素集合重抽樣。
- **選模。** B 在 30 個單元全選規則 G2（`p ≥ 0.5` 才輸出 r，否則 0）；HGB 列 grouped 選 H04 9、H02 3、H01 3 次。

![各方法外測 MAE](../runs/myLinux-real-20261205/figures/mae_by_method.png)

## 與 Matbench 排行榜比較（官方五折，配對）

本組的 `official` 外折與 Matbench 官方切分（`KFold(5, shuffle=True, random_state=18012019)`）逐折列相同，程式中逐折斷言。本組 Dummy（訓練折平均）在五折都與榜單 Dummy 相同（1.1435 eV），可作為對齊檢查。榜單各項目的逐筆預測取自本 repo 追蹤的 `benchmarks/*/results.json.gz`（最後變更 commit `13d9301e`，即上游 XStack 提交；含 expt_gap 的共 14 項，與 2026-11-21 瀏覽器核對的線上榜單一致），所以能在同一批 4,604 筆上做配對比較。區間沿用本報告的元素集合 bootstrap（10,000 次，種子 20261205）。

| 名次（含 B） | 方法 | 官方五折 MAE（eV） | fold SD | B − 該項 [95% 區間] | 判定 |
|---:|---|---:|---:|---:|---|
| 1 | XStack | 0.277 | 0.015 | +0.079 [+0.062, +0.097] | 榜單較佳 |
| 2 | Darwin | 0.287 | 0.009 | +0.070 [+0.048, +0.093] | 榜單較佳 |
| 3 | Ax/SAASBO CrabNet v1.2.7 | 0.331 | 0.008 | +0.026 [+0.006, +0.045] | 榜單較佳 |
| 4 | MODNet v0.1.12 | 0.333 | 0.027 | +0.024 [+0.005, +0.043] | 榜單較佳 |
| 5 | CrabNet | 0.346 | 0.010 | +0.010 [−0.011, +0.031] | 平手 |
| 6 | MODNet v0.1.10 | 0.347 | 0.025 | +0.010 [−0.009, +0.028] | 平手 |
| 7 | Ax+CrabNet v1.2.1 | 0.3566 | 0.028 | +0.000 [−0.020, +0.020] | 平手 |
| **8** | **B hurdle HGB（本組）** | **0.3566** | **0.036** | — | — |
| 9 | Ax(10/90)+CrabNet v1.2.7 | 0.363 | 0.022 | −0.007 [−0.027, +0.014] | 平手 |
| 10 | AlchemBERT | 0.375 | 0.022 | −0.018 [−0.040, +0.004] | 平手 |
| 11 | CrabNet v1.2.1 | 0.376 | 0.023 | −0.019 [−0.041, +0.003] | 平手 |
| 12 | AMMExpress v2020 | 0.416 | 0.022 | −0.060 [−0.091, −0.027] | B 較佳 |
| 13 | RF-SCM/Magpie | 0.446 | 0.020 | −0.089 [−0.106, −0.073] | B 較佳 |
| 14 | gptchem | 0.454 | 0.014 | −0.098 [−0.124, −0.072] | B 較佳 |
| 15 | Dummy | 1.144 | 0.035 | −0.787 [−0.820, −0.754] | B 較佳 |

本組 A（直接 HGB，0.428）會排在 AMMExpress 與 RF-SCM 之間；B − A 在這裡重算為 −0.072 [−0.087, −0.056]，與上方主表一致。

![官方五折上與榜單的比較](../runs/leaderboard-compare/leaderboard_official.png)

**判讀。** B 若上榜約為第 8 名（14 項＋B），與第 5 至 11 名在 95% 區間內平手；前四名（XStack、Darwin、SAASBO 調參的 CrabNet、MODNet v0.1.12）明確較好。只用 Magpie＋HGB 的兩段式，已追上多數深度學習與 AutoML 項目，但追不上 stacking 與大型預訓練模型。

**比較的限制。**
- 名次只相對於上述 14 項，2026-11-21 之後未再核對線上榜單。
- 不是等預算比較：Darwin 用科學語料預訓練的 LLaMA，MODNet 與 CrabNet 的搜尋方式各不相同（見 [leaderboard_methods.md](leaderboard_methods.md)）。榜單只作外部參考。
- 官方五折在本組是對照組，B 設計前已看過首輪 HGB 與 Zhuo 移植在這組折上的結果，所以 B 的官方成績不是乾淨的保留測試。XStack 作者也揭露過類似情形。
- 區間只重抽測試元素集合，不含各榜單項目自身重訓的變異；榜單項目多為單次執行，B 三個 seed 相同（seed SD 0）。B 的 fold SD 0.036 是非 Dummy 項目中最大的，表示 B 在不同折之間的成績起伏最大。

重現（在 `final_project/matbench_expt_gap/`）：`python src/leaderboard_compare.py runs/myLinux-real-20261205/run ../../benchmarks runs/leaderboard-compare`。輸出 [`leaderboard_compare.json`](../runs/leaderboard-compare/leaderboard_compare.json)，含各 results 檔 SHA256。

## 改善判準：B 是否降低真零樣本的誤差貢獻

事前判準（改善報告）是 B 對真零能隙樣本的誤差貢獻差應小於 0。grouped 結果：

| 貢獻（eV，佔全體 MAE） | A | B | B − A [95% 區間] |
|---|---:|---:|---:|
| 真零（gap = 0） | 0.170 | 0.108 | **−0.062 [−0.074, −0.050]** |
| 真正值（gap > 0） | 0.272 | 0.257 | −0.015 [−0.026, −0.003] |

判準成立：B 的收益約八成來自真零材料，正值組也略有改善。真零組 MAE 由 0.319 降到 0.202 eV；正值組由 0.581 降到 0.549 eV。

![誤差貢獻分解](../runs/myLinux-real-20261205/figures/error_contribution.png)

## 消融（grouped，每次只改一項，相對 B）

| 消融 | 外測 MAE | Δ vs B [95% 區間] | 解讀 |
|---|---:|---:|---|
| 1. 組合規則互換（G2→G1） | 0.403 | +0.038 [+0.027, +0.050] | 硬門檻優於 p·r，差異主要在真零組（+0.037） |
| 2. 回歸器改用全部訓練列 | 0.374 | +0.010 [−0.002, +0.021] → 平手 | 真零貢獻再降 0.037，但正值組升 0.047，兩者幾乎抵銷 |
| 3. 移除分類器（只用正值回歸 r） | 1.050 | +0.686 [+0.639, +0.734] | 只在正值列訓練的 r 會把真零材料預測成正值，分類器不可或缺 |
| 4. Oracle 分類（診斷，用外測真值） | 0.201 | −0.163 [−0.185, −0.143] | 分類完全正確時的上限；剩餘誤差全在正值回歸 |

官方五折的消融方向一致（[summary.json](../runs/myLinux-real-20261205/run/summary.json)）。

## 方法圖

![hurdle 方法](../runs/myLinux-real-20261205/figures/method_hurdle.png)

自繪。保留 Zhuo 等（2018，DOI 10.1021/acs.jpclett.8b00124）的「先分類、再只用正值回歸」兩段式；改為 Magpie 132 欄＋HGB，兩元件共用同一列超參數，組合規則由內三折選定。XStack 的 hurdle 專家（[leaderboard_methods.md](leaderboard_methods.md#2-與零非零分組最相關xstack)）是同一想法的 stacking 版本，本組未做 stacking。

## 失敗案例（grouped，seed 5910；HGB 三個 seed 相同）

B 把 2,154 筆真正值中的 206 筆預測為 0（其中 0 < gap ≤ 0.5 eV 的 272 筆中有 34 筆），並把 2,450 筆真零中的 217 筆預測為正值。最大誤差集中在分類器誤判的寬能隙氟化物與含氧酸鹽：

| 化學式 | 真值 eV | p = P(gap>0) | r eV | A eV | B eV | 說明 |
|---|---:|---:|---:|---:|---:|---|
| CaF2 | 9.92 | 0.12 | 9.34 | 4.35 | 0 | 回歸器幾乎正確，分類器判為零，門檻把預測整筆歸零 |
| MnF2 | 9.90 | 0.02 | 3.42 | 0.33 | 0 | 兩模型都失敗；含過渡金屬的氟化物被視為金屬 |
| LaF3 | 6.60 | 0.45 | 5.83 | 4.40 | 0 | p 略低於 0.5，G2 規則的硬切代價 |
| KTi2F7 | 6.40 | 0.12 | 5.85 | 1.50 | 0 | 同上 |
| Rb2Tb3AlF16 | 0（標籤） | 0.53 | 6.58 | 4.08 | 6.58 | 標為零能隙的氟化物；A 也預測 4 eV |
| Na2SO4、RbB5(H2O3)4 | 0（標籤） | 0.87–0.93 | 5.9–6.0 | 4.6–6.5 | 5.9–6.0 | 常見絕緣體卻標為 0，兩模型都預測寬能隙，疑似標籤問題 |

最後兩列與 [#8](https://github.com/Lanli0226/matbench/issues/8) 的標籤溯源同類，只記錄不修改資料。逐筆預測見 [outer_predictions.csv.gz](../runs/myLinux-real-20261205/run/outer_predictions.csv.gz)。

## 限制與什麼會推翻主張

- **RMSE 反向。** B 的 RMSE 高於 A（grouped 0.875 vs 0.817 eV；official 0.890 vs 0.817）。硬門檻把被誤判為零的正值材料整筆預測成 0，產生少數大誤差。主指標事前定為 MAE；若應用在意大誤差（例如篩選寬能隙材料），結論可能不同。
- **近零正值變差。** 0 < gap ≤ 0.5 eV 的 MAE，B 為 0.324、A 為 0.284 eV（grouped）；這些材料最容易被門檻歸零。
- **單一切分。** grouped 與 official 各只有一組切分（split seed 5910）；HGB 無隨機性，三個 seed 不提供額外的獨立證據。換一組元素集合分派，差值大小可能改變。
- **已看過的結果。** 首輪 HGB、Zhuo 移植與第二輪選材的官方及舊 grouped 結果先前已看過；本輪 grouped 外測是凍結規格後的唯一一次開啟，但同一批 4,604 筆資料。
- **只有組成資訊。** 無晶體結構，無法區分同組成不同晶相（見 #8 的標籤問題）。
- **會推翻主張的結果。** 在不同的元素集合分派或外部資料上，B − A 的區間包含 0 或轉正；或用固定預算的其他回歸家族（例如 TabPFN）直接回歸就能消除差距。

## 下一步實驗

以同一 protocol 換 3 個切分 seed 重建 grouped 外折，測 B − A 是否穩定；同時把 G2 的 0.5 門檻改為在內驗證選擇，量化近零正值與 RMSE 的取捨。GPU 的 TabPFN 直接回歸（protocol 中的選用項）可在 Colab 以同流程補做。

## 重現

在 myLinux（或任何 Linux x86_64，Python 3.12）：

```bash
python3 -m venv venv
venv/bin/pip install --no-index --find-links wheelhouse --require-hashes -r requirements.txt   # requirements 由 uv export 產生
taskset -c 0,2,4,6 venv/bin/python final_project/matbench_expt_gap/src/experiment.py inner --run RUN --workers 4
# 拉回並核對 RUN/selection.json 的 SHA256 後：
taskset -c 0,2,4,6 venv/bin/python final_project/matbench_expt_gap/src/experiment.py outer --run RUN --workers 4 --sealed-sha <SHA256>
venv/bin/python final_project/matbench_expt_gap/src/experiment.py summarize --run RUN
venv/bin/python final_project/matbench_expt_gap/src/verify_experiment.py RUN
```

有網路的環境可直接用 `uv run --locked --project final_project/matbench_expt_gap/environments/experiment python …`。合成標籤 smoke 測試加 `--smoke`，輸出不可合併。

## AI 使用揭露

實作、執行、驗算與本報告由 Claude（Anthropic，Claude Code）完成；protocol v1–v3 由 Codex（OpenAI）起草、Claude 審查並經使用者核准；改善階段由 Codex 實作、Claude 複核。所有數字來自本 run 的檔案並經獨立 verifier 重算；使用者決定執行主機與核數。
