# matbench_expt_is_metal：RF/Magpie 重現報告

日期：2026-11-25。使用者指定先做 CPU 基準。已實際完成 **3 個固定種子 × 官方 5 folds = 15 次訓練**，每次 **500 棵 Random Forest**，不是只重算公開預測。

## 1. 原方法與這次重現的邊界

[官方榜單](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/) 的 RF-SCM/Magpie 顯示 BA **0.9167**、F1 **0.9159**，沒有保存可用機率，因此其 probability ROC AUC 為不可得。本次從官方保存的硬標籤依材料 ID 重算比較基準，不能將舊硬標籤 AUC 當成機率 AUC。

[原始方法程式](https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_rf/run.py) 對無結構資料採 Magpie＋500 棵 RF，不調參、不做特徵縮減。此任務只有化學式，所以 **沒有使用 Sine Coulomb Matrix**。

本次重現相同的方法、資料、官方切分及樹數；但不是完全相同的歷史軟體環境，也不能保證原始隨機狀態一致。原提交 seed 未固定，本次預先固定 5910、5911、5912，全數報告，不依測試成績挑種子。細節見[事前規格](rf_magpie_protocol.md)。

2026-11-25 整理至 `final_project/matbench_expt_is_metal/` 後，本報告由既有已驗算結果重新產生，沒有因搬移而重訓。原執行的程式、protocol、鎖檔與原報告保存在 [provenance](../runs/rf_magpie/official-fivefold/provenance)，原 `environment.json` 與數值產物保持不變。

## 2. 資料與前處理

- 官方 **4,921 筆**，2,451 個金屬、2,470 個非金屬；一筆為化學式與金屬標籤。
- 保留原順序、重複組成與所有標籤；官方五折每筆恰有一次測試預測，各折訓練／測試 ID 互斥。
- `ElementProperty.from_preset('magpie', impute_nan=False)`，**132 欄組成描述子**。特徵僅依化學式與固定元素性質表產生，不讀目標；不縮放、不選特徵。
- 本次完整矩陣的 4,921 × 132 值全部有限，所以無須填補或刪除欄／列。沒有默默沿用先前專題的 `impute_nan=True`。
- [歷史 DataCleaner](https://github.com/hackingmaterials/automatminer/blob/9f0cb61d59ac833e4c00e15d433139b48d6f45fd/automatminer/preprocessing/core.py) 的設定是 `feature_na_method='mean', max_na_frac=0.01, na_method_fit='drop', na_method_transform='mean'`。它並非無條件刪除超過 1% 缺值的數值欄；純數值且完全無缺值時，相關清理為恆等操作。若未來元素表產生非有限值，程式會停止，不自行改政策。
- 只使用本任務的訓練標籤，不混入實驗能隙或 MP 資料。分類金屬為正類，決策使用 `P(metal) > 0.5`，並逐折確認與 estimator 的 `predict` 一致。

## 3. 結果：原榜單與本次訓練

| 結果 | BA：五折平均 ± 折間母體 SD | 機率 ROC AUC | Accuracy | F1 |
|---|---:|---:|---:|---:|
| 官方保存預測 | 0.916659 ± 0.006405 | — | 0.916682 | 0.915855 |
| 本次 seed 5910 | 0.915034 ± 0.007319 | 0.972481 | 0.915058 | 0.914163 |
| 本次 seed 5911 | 0.913610 ± 0.005480 | 0.972732 | 0.913635 | 0.912732 |
| 本次 seed 5912 | 0.914827 ± 0.007165 | 0.972508 | 0.914854 | 0.913931 |
| 三個種子的五折平均再取平均 | 0.914490 | 0.972574 | 0.914516 | 0.913609 |

五折平均採各 fold 指標的算術平均；表中的折間 SD 為 `ddof=0`，不是信賴區間。跨三個種子的五折平均 BA 為 **0.914490 ± 0.000628**，此處 ± 是跨種子母體 SD；機率 AUC 為 **0.972574 ± 0.000113**。不要把跨種子 SD 與折間 SD 混在一起。

相對官方保存結果，本次三種子平均 BA 差 **-0.217 個百分點**。這是現代環境、固定種子的同方法比較；不能只因差距小就宣稱歷史執行已逐位元重現，亦不據此宣稱統計顯著勝出或平手。

| Fold | 原保存 BA | 本次三種子平均 BA | 差值（百分點） |
|---|---:|---:|---:|
| fold_0 | 0.924829 | 0.916699 | -0.813 |
| fold_1 | 0.916632 | 0.918643 | +0.201 |
| fold_2 | 0.909481 | 0.908502 | -0.098 |
| fold_3 | 0.922746 | 0.923100 | +0.035 |
| fold_4 | 0.909605 | 0.905507 | -0.410 |

![官方逐折 BA 與重現比較](../analyses/figures/rf_magpie/official-fivefold/fold_balanced_accuracy.png)

下圖固定使用事前第一個種子 5910，不是表現最好的種子；合併該種子的五折 held-out 預測，總計 4,921 筆。

![固定種子的混淆矩陣](../analyses/figures/rf_magpie/official-fivefold/confusion_matrix.png)

固定種子 5910 中，非金屬誤判為金屬 **193 / 2470（7.81%）**；金屬誤判為非金屬 **225 / 2451（9.18%）**。這是固定門檻下的錯誤分布，不據此重新調整分類門檻。

15 次 fit＋predict 計時合計約 **86.7 秒**，每次 2 個 CPU jobs；不含安裝、首次匯入、特徵生成與獨立驗算。此時間僅是本次硬體上的觀察，不是普遍效能保證。

## 4. 版本、差異與限制

| 項目 | 歷史 RF 提交 | 本次 |
|---|---|---|
| Python／平台 | 原完整執行環境未恢復 | 3.12.15／Windows-11-10.0.26300-SP0 |
| sklearn | 0.24.1 | 1.9.1 |
| NumPy | 1.20.1 | 2.5.4 |
| 框架 | Automatminer v1.0.3.20191111、Matbench 0.1.0 | 直接以 sklearn 執行等價的無缺值數值路徑 |
| matminer | 未固定在原 RF requirements 中 | 0.10.1 |
| RF seed | 未固定 | 5910、5911、5912 |
| 正類機率 | 未保存 | 全部保存 |

歷史相依版本、元素性質表、樹演算法實作及未固定的 seed 都可能影響數值。這些是可能原因，本次沒有逐一做版本消融，不能斷言差距由哪一項造成。`max_features='sqrt'` 明確對齊舊分類器 `auto` 的慣例，沒有增加模型搜尋。

團隊已看過官方基準的既有測試結果，此次是已使用公開基準上的固定方法重跑，不是全新保留測試集。相同化學計量的紀錄可能跨官方 folds；本次遵守官方切分，沒有新增化學系統互斥外推，也不把方法重跑當作資料洩漏已完全排除。

## 5. 驗證與保存證據

- 三項小型自我檢查通過：非有限／錯誤維度拒絕、機率門檻與範圍、實際 500 棵估計器的固定種子重跑一致。
- 獨立 `verify.py` 不匯入訓練器：重讀官方壓縮檔與切分，核對全部 ID、原始標籤、公式、機率範圍、硬標籤、每折指標、混淆矩陣、各種子均值／SD 及完整覆蓋。
- 驗證資料、切分、原保存預測、原執行程式快照、protocol 與 uv.lock 的 SHA256；15 次開始／完成事件完整。
- 主要證據：[彙總](../runs/rf_magpie/official-fivefold/summary.json)、[獨立驗算](../runs/rf_magpie/official-fivefold/verification.json)、[環境](../runs/rf_magpie/official-fivefold/environment.json)、[完整套件版本](../runs/rf_magpie/official-fivefold/environment_freeze.txt)、[事件](../runs/rf_magpie/official-fivefold/events.jsonl)。run 內各 `seed_*/fold_*/` 保存逐筆機率 CSV 與 metrics.json。
- 原始資料 SHA256：`8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887`。
- 官方切分 SHA256：`94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d`。
- [查閱的官方榜單快照及固定版來源](../sources/rf_magpie)；完整重跑指令見[README](../README.md)。

本次未重現 XStack、MODNet 或其他排行榜方法，未恢復舊版完整環境，未提交到官方榜單。OpenAI Codex 協助來源查證、程式實作、執行、獨立驗算及報告整理；數字均來自保存的本次執行。
