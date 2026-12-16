# Issue #10 改善｜舊預測錯誤分解與資料卡

本頁數字以 Colab CPU 正式產物為準。Windows 本機先預檢既有官方五折 OOF、資料及切分。Colab 重算歷史誤差、重做資料稽核與切分，並產生 Magpie 特徵。Windows 本機下載後重驗壓縮檔、資料、特徵與每折指標，10 個歷史折、4,604 筆 ID 和 40 個分割均通過。本階段沒有模型訓練。[正式產物](../runs/colab-issue10-improvement/result) · [匯入收據](../runs/colab-issue10-improvement/import_receipt.json)

## Colab 執行與備份

- 2026-12-05 首跑在上傳格匯入 transfer.py 時出現 IndexError。平坦解壓使依路徑推導的 TASK.parents[1] 越界，執行程式尚未啟動，因此沒有備份。修正後依 repo 目錄結構解壓，並將 final_project/matbench_expt_gap/src 加入 sys.path。舊來源包以 -v1-broken-bootstrap.zip 後綴保留。
- 第二次以 Colab CPU 完成。Drive 資料夾為 MyDrive/matbench-issue10/expt-gap-improvement，共保存 3 份執行中快照及 1 份完整快照。完整備份時間為台北 17:06:04，檔名為 expt-gap-issue10-2026-12-05T090604.321173-0000.zip。[執行狀態](../runs/colab-issue10-improvement/run_state.json)
- 修正後來源 ZIP SHA256 為 90e871dbb8b3a33ce75bc6f538e921ad4a672d683d02edbb9ca3de41426f367c。完整備份 ZIP SHA256 為 b7d93c3cfc2da069b0099fc5181706108dbf0b3452cbefd251dcf0798e8d23b1，下載雜湊與 Colab COMPLETE 行相符。[匯入收據](../runs/colab-issue10-improvement/import_receipt.json)

## 零能隙的誤差在 Zhuo 移植較小，正能隙的誤差較大

首輪以 Magpie＋HistGradientBoostingRegressor 直接回歸。Zhuo 一欄使用已追蹤的官方五折 SVC＋SVR 移植結果；該流程的特徵與設定和 HGB 不同。兩套 OOF 都按官方樣本 ID、折、真值逐筆核對，十折全體 MAE 皆與保存結果吻合。資料來源見 [首輪預測](../../runs/official-v1) 與 [Zhuo 五折移植](../../reports/round2-zhuo.md)。

下表單位均為 eV。「貢獻」等於該組絕對誤差總和除以該折全體筆數，零與正組相加即全體 MAE。近零定義為 \(0< E_g\leq0.5\) eV，是正能隙組的子集。合併列按全部 4,604 筆等權。逐折 CSV 另輸出折等權平均和樣本標準差。

| 模型 | 折 | 全體 MAE | 零 MAE | 正 MAE | 零貢獻 | 正貢獻 | 近零 MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| HGB | 0 | 0.4099 | 0.2970 | 0.5392 | 0.1587 | 0.2512 | 0.2167 |
| HGB | 1 | 0.4218 | 0.3119 | 0.5424 | 0.1632 | 0.2585 | 0.2507 |
| HGB | 2 | 0.4802 | 0.3683 | 0.5943 | 0.1860 | 0.2942 | 0.2569 |
| HGB | 3 | 0.4349 | 0.3338 | 0.5565 | 0.1823 | 0.2526 | 0.3375 |
| HGB | 4 | 0.4342 | 0.3550 | 0.5318 | 0.1960 | 0.2381 | 0.2387 |
| HGB | 合併 | 0.4362 | 0.3331 | 0.5535 | 0.1772 | 0.2589 | 0.2612 |
| Zhuo | 0 | 0.3872 | 0.2196 | 0.5794 | 0.1173 | 0.2699 | 0.2894 |
| Zhuo | 1 | 0.3744 | 0.2550 | 0.5056 | 0.1334 | 0.2410 | 0.2908 |
| Zhuo | 2 | 0.4300 | 0.2304 | 0.6335 | 0.1163 | 0.3137 | 0.2995 |
| Zhuo | 3 | 0.3938 | 0.2125 | 0.6118 | 0.1161 | 0.2777 | 0.2630 |
| Zhuo | 4 | 0.3991 | 0.2754 | 0.5516 | 0.1521 | 0.2470 | 0.3289 |
| Zhuo | 合併 | 0.3969 | 0.2387 | 0.5768 | 0.1270 | 0.2699 | 0.2944 |

全體五折等權平均 ± 折間樣本標準差為 HGB **0.4362 ± 0.0267**、Zhuo **0.3969 ± 0.0207** eV。HGB 的真零組佔全體絕對誤差 **40.63%**，Zhuo 為 **32.01%**。HGB 在真零組的平均有號誤差是 +0.3006 eV。Zhuo 把 218／2,154 筆真實正能隙預測為零，其中 27 筆來自 272 筆近零資料。

近零案例按各模型絕對誤差排序。HGB 的 AgSO4（mb-expt-gap-0043）真值 0.18、預測 2.8583 eV，Zhuo 的 Ho2S3（mb-expt-gap-1704）真值 0.50、預測 2.81 eV。兩模型都高估 NaB15（mb-expt-gap-2817），真值 0.32 eV，HGB 預測 1.7848 eV，Zhuo 預測 2.47 eV。完整 544 筆模型與樣本配對見 [近零案例](../runs/colab-issue10-improvement/result/near_zero_cases.csv)。

## 新外測前固定的錯誤判準

- 優先檢驗真零樣本的非零預測誤差。用相同家族、特徵與預算比較 B − A，逐外折先算「真零絕對誤差總和／該折全體筆數」，再等權平均。預期差值小於零。若全體有改善，但零組貢獻未降低，則歷史錯誤分析提出的解釋尚未獲支持。
- 主比較仍為 grouped 全體 MAE，採折等權與同元素集合的配對 95% 區間。區間完全低於零才宣稱 hurdle 較好，含零則依 #10 報平手。正能隙貢獻上升時報告它抵銷了多少零組收益，並分列近零 MAE、預測為零的筆數及近零個案。
- 上述分組只依實驗真值做事後診斷；模型預測時只使用化學式特徵。歷史比較指出要測的機制，模型家族與訓練設定一致的因果對照留待後續階段。

## 資料卡

| 項目 | 紀錄 |
|---|---|
| 資料來源 | Matbench v0.1 官方 expt_gap，整理自 Zhuo et al. (2018) 補充資料。[官方任務說明](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html#matbench-expt-gap) · [官方壓縮檔](https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz) · [Zhuo 論文](https://doi.org/10.1021/acs.jpclett.8b00124) |
| 授權來源 | [Matbench 程式庫](https://raw.githubusercontent.com/materialsproject/matbench/main/LICENSE) 的 LICENSE 為 MIT，範圍寫為軟體與附帶文件。官方任務說明未列壓縮資料的獨立授權，Zhuo 源資料再散布授權尚未確認。來源包與原始檔保留在授權使用者的私有工作流程。 |
| SHA256 | gap 783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2；is_metal 8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887；官方切分 94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d。 |
| 觀測單位 | 一筆是以化學組成表徵的實驗能隙紀錄，目標單位 eV。資料無晶體結構與逐筆量測條件。4,604 筆中有 2,450 筆零能隙（53.21%），2,154 筆正能隙。 |
| 組成規則 | 原子分率四捨五入至小數第 12 位，保留原始列。元素集合以排序後的元素符號為鍵。重複組成保留，由 grouped 切分保證同組同折。 |
| 測試接觸 | 官方五折及第二輪舊分組選材的預測已可見。新 grouped 五折是同一批資料的新分派，後續於 #10 protocol 凍結後評估一次。 |

| 重複組成 | 兩筆實驗能隙（eV） | 官方外折 | 新 grouped 外折 |
|---|---|---|---|
| In1.5Cu0.5Se2.5／In3CuSe5 | 1.24／0.60 | 1／1 | 3／3 |
| Cu1.8S1／Cu9S5 | 2.30／0.00 | 2／3 | 4／4 |
| Te0.5Se0.5／TeSe | 1.00／1.58 | 1／0 | 2／2 |

4,601 個 gap 組成鍵皆出現在 is_metal，共對應 4,605 筆 is_metal 紀錄。唯一雙向配對 4,597 組，以「gap 為零」對照 is_metal 標籤時差異 0 組。其餘 4 個同組成鍵涉及多筆紀錄，保留雙邊明細，不強行配對。Cu–S 組的 is_metal 標籤相反；MnS 在兩份表的零能隙／金屬紀錄一致，晶相疑義仍待溯源。[標籤溯源 #8](https://github.com/Lanli0226/matbench/issues/8)

## 新舊切分

新切分重用 #3 的 partitions 與 check_partition，依 gap>0 分層，seed 5910。每種外層方案覆蓋全部 ID 各一次，每個外折訓練集亦由內三折驗證集各覆蓋一次。五個 grouped 外折和 15 個 grouped 內折的訓練／驗證元素集合與重複組成均零交集。

| 外折 | grouped 測試筆數 | grouped 正能隙 | 官方共享元素集合數 | 官方共享集合的測試筆數 | 官方跨訓測重複組成數 |
|---|---:|---:|---:|---:|---:|
| 0 | 921 | 431 | 207 | 254 | 1 |
| 1 | 921 | 431 | 201 | 251 | 1 |
| 2 | 921 | 431 | 199 | 269 | 1 |
| 3 | 920 | 430 | 186 | 235 | 1 |
| 4 | 921 | 431 | 201 | 243 | 0 |

官方五折合計 1,252 筆測試列的元素集合亦出現在該折訓練集；2 個重複組成鍵跨官方外折，4 筆對應測試列。新舊 grouped 全部測試 ID 與全部群組的聯集相同（4,604／3,705）。對照第二輪保存的 seed 5910、固定候選的測試 ID，25 個折配對都有交集。新舊同編號外折的 ID 交集依序 219、204、175、203、184 筆，元素集合交集為 148、151、137、162、134 組。完整交集見 [折交集 CSV](../runs/colab-issue10-improvement/result/prior_fold_overlap.csv)。舊選材產物保存外折逐筆 ID，內折只保存彙總，因此這裡的逐筆交集限外折。[第二輪選材](../../reports/round2-screening.md)

正式 splits.json 的 SHA256 為 7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6，與本機預檢逐位元一致。5 份 CSV 的內容在將 Windows CRLF 轉為 LF 後一致。正式 Magpie 矩陣為 4,604 × 132，沿用固定元素表填補，SHA256 為 13bb6d1b0c0256e3c1412f89d191d6660522dfd2df03680bbe785b5236216d66。本機 verifier 檢查矩陣雜湊、欄位順序及數值有限，並重算三筆樣本特徵。OpenAI Codex 用於實作、驗算與文稿整理。[正式雜湊清單](../runs/colab-issue10-improvement/result/checkpoint.json)
