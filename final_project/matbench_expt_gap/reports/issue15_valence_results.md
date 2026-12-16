# Issue #15｜TB 價電子 C 組消融結果

TB–C(p) 的 Brier 差為 **−0.0005 [−0.0014, +0.0005]**，在事前界線內實質等效。四項 gate 區間均落在各自事前界線內。TB–C(r) 在所有真實正值上的 MAE(r) 差為 **−0.0012 [−0.0057, +0.0031] eV**，在事前界線內實質等效。

## 設計與證據

依[事前規格](issue15_valence_protocol.md)與外測前提交 `ad0d92a9`，在 #12 的三組元素集合互斥切分（5913／5914／5915）比較 Full TB、只移除 p 分支 C 組的 TB–C(p)、只移除 r 分支 C 組的 TB–C(r)。每次只排除 30 欄，保留 102 欄原序。沿用每折封存參數、模型 seed 5910、T4、TabPFN 10.2.0／V3.5 和 G2@0.5。分類器擬合全部 train 列，回歸器擬合所有真實正值 train 列。既有直接回歸 T 的 grouped MAE 是 0.3706 eV，作背景對照。

兩組同批派送，30 次完成、無外折重派。第一個工作開始到最後一個結束為 19.2 分鐘，p／r 的 fit 加 predict 分別為 11.7／5.9 分鐘。Drive 最終備份時間為台北 2026-12-09 14:40:30，路徑 `MyDrive/matbench-issue15/gpu/issue15-run-0140aed3dad7-20261209T064030Z-1796798430159627475-final.zip`，下載 SHA256 與 Drive 讀回一致（`9addb0a0ad85ec881a737c95483fd81f323bdda5afee94ba00721afed2549ef3`）。

## 五折與三組切分等權平均

每組切分均有 4,604 筆外測列，真零 2,450、正值 2,154、小正能隙 272。真零判正率以真零為分母，小正值判零率以 0 < gap ≤ 0.5 eV 為分母。逐折分母見表格。

| 指標 | Full TB | TB–C(p) | TB–C(r) | C(p) − Full（95% CI） | C(r) − Full（95% CI） |
|---|---:|---:|---:|---:|---:|
| Gate Brier | 0.0614 | 0.0609 | 0.0614 | −0.0005 [−0.0014, +0.0005] | +0.0000 [+0.0000, +0.0000] |
| Gate ROC-AUC | 0.9727 | 0.9732 | 0.9727 | +0.0005 [−0.0002, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| 真零判正率 | 0.0736 | 0.0732 | 0.0736 | −0.0004 [−0.0037, +0.0029] | +0.0000 [+0.0000, +0.0000] |
| 小正值判零率 | 0.1202 | 0.1269 | 0.1202 | +0.0068 [−0.0035, +0.0190] | +0.0000 [+0.0000, +0.0000] |
| 所有正值 MAE(r)（eV） | 0.3801 | 0.3801 | 0.3789 | +0.0000 [+0.0000, +0.0000] | −0.0012 [−0.0057, +0.0031] |
| 小正值 MAE(r)（eV） | 0.3974 | 0.3974 | 0.3920 | +0.0000 [+0.0000, +0.0000] | −0.0054 [−0.0121, +0.0016] |
| 端到端 MAE（eV） | 0.3193 | 0.3214 | 0.3184 | +0.0021 [−0.0042, +0.0082] | −0.0009 [−0.0029, +0.0011] |
| 端到端 RMSE（eV） | 0.8107 | 0.8133 | 0.8102 | +0.0026 [−0.0145, +0.0190] | −0.0005 [−0.0045, +0.0034] |
| 真零 MAE（eV） | 0.1600 | 0.1604 | 0.1596 | +0.0004 [−0.0092, +0.0097] | −0.0004 [−0.0016, +0.0009] |
| 正值 MAE（eV） | 0.5005 | 0.5044 | 0.4990 | +0.0040 [−0.0036, +0.0118] | −0.0014 [−0.0055, +0.0024] |
| 小正值 MAE（eV） | 0.3164 | 0.3040 | 0.3098 | −0.0124 [−0.0327, +0.0029] | −0.0066 [−0.0119, −0.0013] |

兩組端到端 MAE 的配對區間皆跨零。C(p) 的小正值判零率差為 +0.68 個百分點，區間上界 +1.90 個百分點，接近事前 +2 個百分點界線。C(r) 的小正值端到端 MAE 區間整段低於零，屬分層的探索性訊號；小正值 MAE(r) 的區間仍跨零。

主指標分切分差（5913／5914／5915）：

| 比較 | 5913 | 5914 | 5915 | 切分 SD |
|---|---:|---:|---:|---:|
| C(p) − Full，Brier | −0.0004 | −0.0007 | −0.0003 | 0.0002 |
| C(r) − Full，MAE(r)（eV） | −0.0020 | −0.0006 | −0.0012 | 0.0007 |

區間以元素集合配對重抽 10,000 次，同一元素集合跨折與切分共用抽樣權重；丟棄 0 次空分母抽樣。區間以已擬合模型為條件。#12 已使用同一批資料，這是探索性消融。其餘欄位可能含價電子代理資訊，結果不能辨識物理因果。官方五折與排行榜不在本比較內。

## 逐項驗收與重現

| Issue 驗收項目 | 複核證據 |
|---|---|
| 外測前凍結規格、欄位、雜湊、參數和界線 | Git commit `ad0d92a9` 的 protocol、[欄位清單](../runs/tb-valence-preregistered/columns.csv)和[manifest](../runs/tb-valence-preregistered/manifest.json)。兩次本機 preflight 核對 #4 欄位與 #12 檔案，T4 開跑前驗證 checkpoint。 |
| 每組只改指定分支、重用值與 Full 一致 | 核對 15 折的 mask、每筆 p／r 及外測 ID。獨立表格檢查直接比較序列，核對 #12 的 Full TB gate 輸出。 |
| 兩組都完成、保存預測與失敗紀錄 | 30 份外折收據、帳本和日誌保存在原始 ZIP。兩組同批啟動，41,436 列預測含 Full。 |
| 獨立重算 | `verify_valence.py` 直接從來源、ZIP 收據及標籤重建 G2@0.5、覆蓋、分層指標和配對區間。另以 scikit-learn 交叉核對 45 筆逐折指標與 30 筆逐折差。 |
| 可重跑指令、結果表與兩組結果 | 使用 [Colab notebook](../analyses/issue15_valence_colab.ipynb) 與原始碼 ZIP。驗證與表格列於下方。 |

執行時使用相同的來源包、事前規格 commit 與 manifest SHA256。首次執行在 Colab 第一格授權並完成前置檢查，第二格執行兩組，第三格下載結果。從已驗證備份復算的入口如下：

```text
python final_project/matbench_expt_gap/src/verify_valence.py SOURCE_ROOT ISSUE12_GPU_OUTER_ZIP --check FROZEN_DIR
python final_project/matbench_expt_gap/src/verify_valence.py SOURCE_ROOT ISSUE12_GPU_OUTER_ZIP --run EXTRACTED_RUN_DIR --out NEW_RESULT_DIR
```

`SOURCE_ROOT` 是 `issue15-gpu-src.zip` 的解壓根目錄，`FROZEN_DIR` 為其中的 `final_project/matbench_expt_gap/runs/tb-valence-preregistered`。來源 ZIP SHA256 為 `0140aed3dad7a4f07773d0b59ce9eb1aed2dc5a7dc15686408f68a6e5c7de4d3`。Colab 已將其備份在 `MyDrive/matbench-issue15/gpu/issue15-src-0140aed3dad7.zip`。#12 的外測 ZIP 是 `gpu-4bee04a1777c-r2-outer-20261206T114556-final.zip`，SHA256 見事前 manifest。#15 的原始收據及日誌留在 Drive 最終 ZIP。驗證重算保存的輸出，尚未獨立重訓兩組。Codex 協助執行、驗算與整理報告。

[逐筆預測](../runs/tb-valence-ablation/predictions.csv.gz) · [逐折指標](../runs/tb-valence-ablation/fold_metrics.csv) · [逐折配對差](../runs/tb-valence-ablation/paired_fold_deltas.csv) · [驗算與全部配對區間](../runs/tb-valence-ablation/verification.json)
