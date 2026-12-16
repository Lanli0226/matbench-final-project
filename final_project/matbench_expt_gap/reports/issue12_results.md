# Issue #12 結果：hurdle 在三組新 grouped 切分上的穩健性、門檻優化與 TabPFN 強基準

**一句話主張。** 在三組事前凍結、元素集合互斥的新切分上，#10 的 hurdle B 相對直接回歸 A 的改善**穩定成立**（−0.070 eV，三個切分都判 B 較佳）。但主要比較 **B 對強基準 S 判為平手**（−0.001 eV，95% 區間 −0.015 至 +0.012）；15 個單元的 S 全選了 TabPFN 直接回歸 T。把 hurdle 的 p 和 r 都換成 TabPFN 的 **TB**，外測 MAE 0.319 eV，比 T 低 0.051 eV、比 B 低 0.050 eV，三個切分都判 TB 較佳。

規格：[robustness_tabpfn_protocol.md](robustness_tabpfn_protocol.md)（SHA256 `48ea249c…defe`，任何真實標籤 fit 前凍結）。承接 [#10 結果](issue10_results.md)。摘要與驗算輸出：[`runs/robustness-summary/`](../runs/robustness-summary/)。封存選擇：[`runs/robustness-sealed/`](../runs/robustness-sealed/)。

## 執行與驗算

| 項目 | 內容 |
|---|---|
| 切分 | [`splits_robustness.json`](../runs/robustness-splits/splits_robustness.json)（SHA256 `5ea081b5…81e7`）：seed 5913／5914／5915，各 5 個外折 × 3 個內折，元素集合互斥、依 `gap>0` 分層，與 #10 的 5910 切分相異 |
| CPU | myLinux（WSL2）test 帳號，`taskset -c 0,2,4,6`，4 個單執行緒 worker；#10 鎖檔（`73b3548c…`）。A、B、B′、R01、C04、消融 |
| GPU | Colab Tesla T4；`tabpfn==10.2.0`、`ModelVersion.V3_5`，權重 SHA256 `ece4d67e…`，鎖檔 `e0c4b4d6…`。T 與 TB |
| fit 數 | CPU：內 540、外 79（上限 90；消融 2 只在 B 的列不同於 A 時另擬），0 重試。T：內 180、外 15，0 重試。TB：內 360（兩片 184＋176）、外 30；tb0 因 runtime 斷線重派 1 次（帳本 185 行，每片上限 187） |
| 牆鐘 | CPU 內 1.1 分、外 2.6 分。T 內 108.7 分（平均 32.4 s／fit）、外 17.2 分。TB 內 tb0 92.5 分（含斷線）、tb1 85.5 分，外 21.9 分。GPU 與 CPU 的運算量不可比，只分列 |
| 封存 | CPU 與 T 內折完成後，Windows 重算並寫入 `selection_combined.json`（SHA256 `b47662d0…7f42`）；TB 內折另封存為 `selection_tb.json`（`1e90839f…a99a`）。兩邊外測都以 `--sealed-sha` 核對後才開，每份只開一次 |
| 驗算 | [`verify_robustness.py`](../src/verify_robustness.py)（不匯入執行程式）：輸入、切分與 protocol 的 hash；540／180／360 內折數與帳本上限；T4 與權重 SHA；由內折預測重算 15 單元的 A、B、B′、T、S 與 TB 選擇，全部一致；外測 ID 恰為各外折；由 p／r 依規則重建 B、B′、TB；13 個方法的逐折指標、11 組配對差的平均與 split SD、主要合併區間、三個切分的 B−A 區間全部獨立重算一致。輸出 [`verification.json`](../runs/robustness-summary/verification.json) |
| CPU 乾淨重跑 | 2026-12-06 於 myLinux 新目錄 `replay-20261206`：全新 venv（#10 同一批 hash 鎖定 wheel）、原始輸入、HEAD 執行程式（experiment.py `c31b9cec…`、robustness.py `f67fa8cd…`），以同一份封存選擇重跑 CPU 內 540、外 79。619 個 fit 的 `pred.npy`／`rows.npy` SHA256 與原執行**全部相同**；以重跑結果重建的 `summary.json`、`unit_metrics.csv` 位元相同（SHA `a9d23b54…`），`outer_predictions.csv.gz` 解壓後相同。快照 SHA256 `0884db1e…3f3d`。重跑時同機另有其他使用者的程序佔用部分核心，只影響牆鐘 |
| GPU pilot | 合成標籤、`n_estimators=32`、訓練 3,684 列與查詢 920 列：reg fit 2.2 s＋predict 83 s、8.9 GB VRAM；clf 1.4＋93 s、8.7 GB；pos 1.1＋48 s、9.0 GB。T4 的 15 GB 內可跑，T 網格維持 4／8／16／32。CUDA 分配器的 OOM 警告由 memory-saving 模式自動重試，不影響結果 |
| 前置測試 | 合成標籤 smoke：CPU 全流程、GPU 流程、TB 選擇與 summary／verifier 含 TB；竄改 TB 選擇時 verifier 會拒絕 |

## 主表（外測 MAE，eV；每切分平均 5 折再平均 3 切分；[ ] 為合併元素集合 bootstrap 95% 區間）

內驗證 MAE 是各單元選中設定在內三折的平均，只用來選模。

| 層 | 方法 | 內驗證 MAE | 外測 MAE | split SD | 三切分（5913／5914／5915） |
|---|---|---:|---:|---:|---|
| 基準 | Dummy 中位數 | — | 0.976 [0.927, 1.025] | 0.000 | 0.976／0.976／0.976 |
| 基準 | RF R01（#10 固定） | — | 0.463 [0.442, 0.484] | 0.003 | 0.460／0.464／0.463 |
| 基準 | CatBoost C04（#10 固定） | — | 0.456 [0.435, 0.477] | 0.004 | 0.452／0.460／0.456 |
| 直接回歸 | A（HGB） | 0.470 | 0.440 [0.419, 0.460] | 0.001 | 0.440／0.439／0.440 |
| 強基準 | T（TabPFN 直接回歸）＝S | 0.416 | 0.371 [0.351, 0.390] | 0.001 | 0.370／0.371／0.371 |
| hurdle | B（HGB，規則 {G1, G2@0.5}） | 0.395 | 0.370 [0.347, 0.393] | 0.006 | 0.365／0.368／0.376 |
| 優化 | B′（B 的列，8 種門檻） | 0.389 | 0.361 [0.338, 0.384] | 0.007 | 0.353／0.366／0.363 |
| 延伸 | **TB**（TabPFN p＋r，同規則） | 0.360 | **0.319** [0.297, 0.341] | 0.003 | 0.321／0.321／0.316 |
| 上限 | oracle（真實 `gap>0` 當 p，B 的 r） | — | 0.206 [0.194, 0.219] | 0.001 | 0.207／0.205／0.206 |

S 是每單元在 A 與 T 之間依內驗證選出的強基準；15 單元全選 T，所以 S 與 T 的外測相同。

![各切分外測 MAE](../runs/robustness-summary/figures/robust_mae_by_split.png)

三個切分（彩色）與合併（黑）的點幾乎重疊：方法間的排序在三組切分上都相同，切分造成的差異（split SD ≤ 0.007 eV）遠小於方法間差距。

**次指標（三切分平均）**

| 方法 | RMSE | 真零 MAE | 正值 MAE | 近零正值 MAE | 零的誤差貢獻 | 正的誤差貢獻 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.804 | 0.319 | 0.577 | 0.307 | 0.170 | 0.270 |
| T | 0.734 | 0.254 | 0.504 | 0.258 | 0.135 | 0.236 |
| B | 0.895 | 0.202 | 0.559 | 0.355 | 0.108 | 0.262 |
| B′ | 0.878 | 0.159 | 0.591 | 0.349 | 0.085 | 0.276 |
| TB | 0.811 | 0.160 | 0.500 | 0.316 | 0.085 | 0.234 |

hurdle 的收益幾乎都來自真零樣本：B 比 A 的零貢獻少 0.062，正貢獻只少 0.008。代價是 RMSE 變大、近零正值的誤差變大：被門檻歸零的小能隙樣本誤差變大。TB 同時保有零的收益，並把正值 MAE 降到與 T 相同（0.500 對 0.504）。

## 預先登記的比較（ΔMAE，eV；合併區間與各切分區間）

| 比較 | 角色 | ΔMAE | 合併 95% 區間 | 合併判定 | 各切分判定（5913／5914／5915） |
|---|---|---:|---|---|---|
| **B − S** | 主要 | −0.0012 | [−0.0145, +0.0121] | **平手** | 平手／平手／平手 |
| B − A | 穩健性 | −0.0700 | [−0.0839, −0.0562] | B 較佳 | 皆 B 較佳 → **穩定** |
| B′ − B | 門檻優化 | −0.0085 | [−0.0156, −0.0014] | B′ 較佳 | 平手／平手／平手 |
| TB − T | 延伸 | −0.0514 | [−0.0626, −0.0408] | TB 較佳 | 皆 TB 較佳 |
| TB − B | 延伸 | −0.0502 | [−0.0639, −0.0369] | TB 較佳 | 皆 TB 較佳 |
| B − T | 次要 | −0.0012 | 同 B − S | 平手 | — |
| T − A | 次要 | −0.0689 | [−0.0787, −0.0592] | T 較佳 | 皆 T 較佳 |

![預先登記的配對差](../runs/robustness-summary/figures/robust_deltas.png)

各切分的 B−A 區間：5913 [−0.092, −0.057]、5914 [−0.088, −0.055]、5915 [−0.080, −0.048]。bootstrap：10,000 次有效抽樣，合併抽樣 0 次作廢。

**判讀**

- **#10 的主張在新切分上成立。** B 相對 A 的差在三個切分都落在 −0.064 至 −0.075，和 #10 的 −0.077 同量級。依 protocol，不需要把主張收窄為「只在原切分成立」。
- **hurdle 沒有贏過強基準。** TabPFN 直接回歸 T 已達到同樣的外測 MAE（0.371 對 0.370）。所以「B 比 A 好」的意義要限定在同一個 HGB 家族內。不能說 hurdle 結構勝過強模型。
- **B′ 依 protocol 判為有效，但證據弱。** 合併區間上界 −0.0014 < 0，符合採用條件；三個切分各自的區間都含 0。報告採用 B′，同時註明效果小、只在合併後可分辨。
- **TB 是本輪最好的方法。** 在同樣 8 個候選的搜尋預算下，TB 比 T 與 B 都好約 0.05 eV，三個切分方向一致。它結合了 hurdle 在真零樣本的收益（零貢獻 0.085）與 TabPFN 在正值的精度（正值 MAE 0.500）。TB 是 protocol 內的延伸：在 T 內折完成後、看任何外測前由使用者決定執行，並在外測前另行封存。

## 與 Matbench 排行榜的關係

**本輪的數字不能放進排行榜排名。** 榜單成績是官方五折（隨機 KFold）上的 MAE；本輪全部結果，包括 TB 的 0.319 eV，都來自元素集合互斥的 5913／5914／5915 切分，測試集不同，難度也不同。#10 同時跑了兩種切分，grouped 比官方難：A 0.441 對 0.428，B 0.364 對 0.357（eV）。這個落差只作背景，不拿來推估 TB 的榜單名次。

能直接上榜比較的是 #10 在官方五折的 B（0.357 eV）。逐筆配對比較見 [#10 報告的榜單一節](issue10_results.md#與-matbench-排行榜比較官方五折配對)：B 約為第 8 名（14 項＋B），與第 5 至 11 名平手，前四名（XStack 0.277、Darwin 0.287、SAASBO CrabNet 0.331、MODNet v0.1.12 0.333）明確較好。

### #14｜T、TB 的官方五折參考成績

#14 依[事前規格](issue14_protocol.md)和[一次派送修訂](issue14_protocol_amendment_01.md)，在官方外五折內各用三折選 T 與 TB。TabPFN 3.5 模型 seed 為 5910，各折等權平均，fold SD 為樣本標準差（ddof=1）。B 沿用 #10 的官方預測，三個模型 seed 逐筆預測相同。

| 方法 | 折 0 | 折 1 | 折 2 | 折 3 | 折 4 | 平均 MAE（eV） | fold SD（eV） | 參考名次／17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TB（TabPFN hurdle）** | 0.3005 | 0.2981 | 0.3606 | 0.2814 | 0.3031 | **0.3087** | 0.0302 | **3** |
| T（TabPFN 直接回歸） | 0.3405 | 0.3485 | 0.3974 | 0.3275 | 0.3467 | 0.3521 | 0.0266 | 8 |
| B（HGB hurdle，#10） | 0.3565 | 0.3217 | 0.4171 | 0.3366 | 0.3514 | 0.3566 | 0.0364 | 10 |

| 配對比較 | ΔMAE（eV） | 95% 配對區間（eV） | 判定 |
|---|---:|---:|---|
| TB − T | −0.0434 | [−0.0549, −0.0321] | TB 較佳 |
| TB − B | −0.0479 | [−0.0631, −0.0329] | TB 較佳 |
| T − B | −0.0045 | [−0.0190, +0.0095] | 平手 |
| TB − MODNet v0.1.12 | −0.0239 | [−0.0417, −0.0059] | TB 達到前四門檻 |
| TB − Ax/SAASBO CrabNet | −0.0222 | [−0.0410, −0.0037] | TB 較佳 |
| TB − Darwin | +0.0222 | [+0.0011, +0.0438] | Darwin 較佳 |
| TB − XStack | +0.0315 | [+0.0152, +0.0480] | XStack 較佳 |

TB 對 MODNet v0.1.12 的上界 −0.0059 eV 低於零，符合預設前四門檻。加入 T、TB、B 後，TB 依點估計排 17 項中的第 3，XStack 與 Darwin 的配對區間也支持兩者優於 TB。區間以相同 4,604 筆測試列對齊，對元素集合配對重抽 10,000 次，並讓同一元素集合共用五折權重。變異只涵蓋該重抽。這五個官方折已在 #10 使用，名次是參考；#12 的 0.319 eV 仍屬 grouped 實驗。

Colab T4 完成 180 內折與 15 外折 fits，帳本含一次因中斷而重派的內折工作，共 196 次派送。從第一筆完成工作的起始到最後一筆結束，內折約 95.0 分鐘、外折約 13.8 分鐘。獨立驗證器逐筆核對內折收據、重算五折選擇，再以封存的 SHA256 對上外折 run；核對外測 ID 並重算五折 MAE、fold SD 與全部榜單配對區間。五折 T 依序選 T04／T04／T04／T04／T01；TB 都選 G2@0.5，列為 T03／T04／T01／T04／T01。執行器與驗算由 Codex 協作，Colab 授權與執行由使用者操作。

[完整榜單與配對區間](../runs/issue14-official/leaderboard_compare.json) · [逐筆外測預測](../runs/issue14-official/outer_predictions.csv.gz) · [封存選擇](../runs/issue14-official/selection.json) · [驗證與 Drive 雜湊](../runs/issue14-official/verification.json) · [榜單圖](../runs/issue14-official/leaderboard_official.png)

## 選擇統計（15 單元）

- A：H04 9、H02 6。B：H02-G2@0.5 8、H04-G2@0.5 7。B′：G2@0.7 7、G3@0.1／0.2 5、G2@0.6 2、G2@0.5 1。
- T：T04 9、T01 3、T02 3。S：T 15。
- TB：規則全選 G2@0.5；列 T03 5、T04 5、T01 3、T02 2。
- B 的內驗證全選 G2@0.5（硬門檻），與 #10 一致；B′ 多數偏向更高門檻（0.6–0.7），代表多猜零有利於 MAE。

## 消融（相對 B，每次只改一項）

| 消融 | ΔMAE | 合併 95% 區間 | 判定 |
|---|---:|---|---|
| 1. 換規則（G1 ↔ G2@0.5） | +0.0229 | [+0.0146, +0.0311] | B 較佳 |
| 2. 回歸器用全部列（含零） | +0.0013 | [−0.0084, +0.0108] | 平手 |
| 3. 無分類器（p = 1） | +0.6910 | [+0.6461, +0.7384] | B 較佳 |
| 4. oracle 分類器 | −0.1634 | [−0.1837, −0.1440] | oracle 較佳 |

分類器與硬門檻是收益來源；回歸器只用正值列沒有可分辨的影響。oracle 顯示：分類錯誤仍佔剩餘誤差的大部分（0.370 → 0.206）。

## 限制與什麼會推翻主張

- 區間只涵蓋元素集合重抽，不含重訓、重新選模與換切分的變異；三個切分各自的區間與 split SD 已並列。
- TabPFN 的預訓練成本與 GPU 運算量不計入，「等搜尋預算」只對齊候選數與選模規則。
- **B′ 與 TabPFN 的設計看過 #10 外測。** 兩者都是在看過 #10 兩組外測（grouped 5910、官方五折）後才加入的；新切分重用同一批 4,604 筆、3,705 組元素集合，只是重新分派。因此本輪是穩健性分析，不是獨立外部測試，B′ 的小幅改善尤其可能含有設計時的樂觀偏差。
- TB 是延伸比較，不是主要比較；它的勝出不改變主要結論（B − S 平手）。
- **#12 的 grouped 成績只用於穩健性分析。** TB 與 T 的官方五折參考名次見本報告的 #14 榜單段落。
- GPU 重現**已通過**：新的 Colab T4 runtime（node `7b990b95`，與原內折 `9b9ca2fd`、外測 `b2fade02` 不同）重跑 split 5913 的 T（內 60＋外 5＝65 fits）。5 個單元重算的選擇都與封存版相同（T01、T04、T04、T02、T04），逐筆預測差與單元 MAE 差皆為 0（位元相同，容差 1e−3／1e−4 eV）。結果見 `runs/robustness-summary/gpu_repro.json`。只重現了 T 的一個切分；TB 與其他兩個切分的 T 仍是單次執行，但用的是同一套程式與環境。CPU 部分（A、B、B′、R01、C04、消融）已由乾淨重跑確認位元相同。

## 下一步

- 驗收項目已全部完成：CPU 乾淨重跑 619 個預測 SHA256 全部相同；GPU 重現 65 fits 位元相同（`gpu_repro.json`）。
- 期末報告的主模型改用 TB，並以 B − S 平手說明「hurdle 結構」與「強回歸器」的貢獻要分開看。
- 剩下的誤差主要在分類：oracle 0.206 對 B 0.370。改進方向是分類器本身（例如 XStack 的堆疊分類），而不是再調門檻；B′ 的收益只有 0.009 eV。
- **官方五折延伸已完成。** #14 在內折選擇封存後開外測，TB 的 MODNet 配對區間通過前四門檻。詳見本報告的榜單段落。
- 選做：TB 的失敗案例（近零正值被歸零的材料）。這需要新的 protocol，不能用本輪外測調整。

## 重現

```bash
# Windows，experiment 環境
python src/robustness.py select --cpu-run CPU_RUN --gpu-run GPU_INNER_RUN --out runs/robustness-sealed
python src/robustness.py select-tb --tb-runs TB0_RUN TB1_RUN --out runs/robustness-sealed
# myLinux：outer --host cpu --sealed-sha b47662d0…；Colab：notebook 第 2 格 STAGE='outer'（T 後 TB）
# GPU 重現：Colab 新 runtime，STAGE='repro'；之後
python src/gpu_repro_check.py runs/robustness-sealed/selection_combined.json GPU_INNER_RUN GPU_OUTER_RUN REPRO_RUN runs/robustness-summary/gpu_repro.json
python src/robust_figures.py runs/robustness-summary runs/robustness-summary/figures
python src/robust_summary.py runs/robustness-sealed/selection_combined.json CPU_RUN GPU_OUTER_RUN runs/robustness-summary \
    --tb runs/robustness-sealed/selection_tb.json TB_OUTER_RUN
python src/verify_robustness.py runs/robustness-sealed/selection_combined.json CPU_RUN GPU_INNER_RUN,GPU_OUTER_RUN \
    runs/robustness-summary --tb runs/robustness-sealed/selection_tb.json TB0_RUN TB1_RUN TB_OUTER_RUN
```

執行目錄（未進版控，Windows `final_project/work/`）：`issue12-cpu-outer/x/run`（CPU 內＋外，快照 SHA `6d90b32f…9199`）、`issue12-gpu-r2`（T 內）、`issue12-tb0`、`issue12-tb1`（TB 內）、`issue12-gpu-outer`（T 與 TB 外，zip SHA `bcf09787…19a9`）、`issue12-gpu-repro`（GPU 重現，zip SHA `ec20264b…2eaa`）。

## AI 使用揭露

實驗程式、摘要、驗算與本報告由 Claude（Claude Code）撰寫；protocol 經 Codex 審查並由使用者核准。Colab 的授權、密鑰與部分執行由使用者操作。所有數字由 `robust_summary.py` 產生，並經獨立 verifier 重算。
