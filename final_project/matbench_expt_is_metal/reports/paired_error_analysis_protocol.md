# Issue #5 RF 與 TabPFN 錯分材料配對分析事前規格

固定於 2026-12-02 01:05（台北），在讀取任何 RF⋈TabPFN 配對結果之前寫成。這份分析只讀既有的 out-of-fold 預測，不訓練模型，也不依錯誤案例回頭調整已評估的模型。

## 研究問題

在相同材料、seed 與 fold 下，TabPFN 相較 RF 改善了哪些錯誤？哪些材料兩個模型都錯分？這些失敗和元素集合、訓練折是否見過同一元素集合、描述子距離，以及事後配對到的實驗能隙之間，是否有可查證的關聯？

## 輸入（全部固定 hash）

| 輸入 | 位置 | SHA256 |
|---|---|---|
| 原始資料 | `downloads/matbench/matbench_expt_is_metal.json.gz` | `8f2a4f9b…0887` |
| Magpie 特徵 | `runs/rf_magpie/official-fivefold/features.npz` | `0448471d…b35d` |
| 官方切分 | `matbench/matbench_v0.1_validation.json` | `94c17bc3…a6d` |
| issue #3 切分 manifest | `runs/grouped_classifier/splits.json` | `93a0a894…dc2b` |
| official 預測 | `runs/classifier_comparison/colab-t4-20261126/{rf,tabpfn}/<seed>/fold_<k>/predictions.csv.gz` | 逐檔核對 `artifact_hashes.json`（`9b6a3877…9f41`） |
| grouped 預測 | `runs/grouped_classifier/verified-180/grouped/{rf,tabpfn}/<seed>/<k>/predictions.csv.gz` | 逐檔核對同目錄 `result.json` 的 `predictions_sha256` |
| 事後診斷能隙 | `downloads/matbench/matbench_expt_gap.json.gz` | `783e7d14…75b2` |

完整 hash 由程式寫入 run 目錄的 `manifest.json`。輸入 hash 不符時，程式直接停止。

## 配對與門檻

- 主比較是 RF fixed vs TabPFN fixed。issue #3 的 tuned RF 不納入這次分析，原因寫在報告的 limitations。
- 配對鍵是 `(protocol, seed, fold, id)`，seeds 為 5910、5911、5912。fold 歸屬以切分檔為準：official 用官方切分，grouped 用 `splits.json` 的 `folds.grouped`。兩個 protocol 都只有一組 fold，三個 seed 共用同一組，只有模型的 random_state 不同。
- 每個 `(protocol, seed)` 對兩個模型做 inner join，要求：
  - 剛好 4,921 個唯一 ID，一對一對應；
  - 每筆的 fold 與切分檔一致；
  - 兩個模型的 target 相同，且都等於原始 gzip 的標籤；
  - 機率有限，且落在 [0,1]。

  任一條不成立就停止，不刪資料、不補值。
- 正類為 metal。hard prediction 一律用嚴格的 `p > 0.5`。RF 有 500 棵樹，`p = 0.5` 判為 0，和原始評分一致。
- 先由逐筆預測重算每個 fold 的 confusion matrix、BA、AUC 和 Brier，與原始 `metrics.json`／`result.json` 比對。容差：confusion 必須完全相同，BA、AUC、Brier 的差 ≤ 1e-9。
  - 修訂（2026-12-02 約 01:10，尚未產生任何配對結果）：official TabPFN 的 CSV 機率只存到約 10 位有效數字，第一次執行時 Brier 與原紀錄差 2.3e-9，BA、AUC 則完全相同。因此 Brier 的容差改為 ≤ 1e-6，其他容差不變。每個 fold 的實際差值存在 `metric_recompute_checks.csv`。

## 四象限與錯誤類型

每個 `(protocol, seed, id)` 分到下列四類之一：

| 類別 | RF | TabPFN |
|---|---|---|
| both correct | 對 | 對 |
| RF only correct | 對 | 錯 |
| TabPFN only correct | 錯 | 對 |
| both wrong | 錯 | 錯 |

- 錯誤類型：FN 是真實 metal 預測成非金屬，FP 是真實非金屬預測成 metal。
- 距離門檻：`|p − 0.5|`。
- 跨 seed 一致性以材料為單位計算，每個 protocol 內記錄：該材料在 3 個 seed 中各類別出現幾次，以及三次是否落在同一類（stable）。同一材料的三次結果不當成三個獨立樣本。

## 統計量

- SD 一律用 ddof=1。
  - seed SD：3 個 seed 平均值之間的 SD。
  - fold SD：15 個 `(seed, fold)` 配對差之間的 SD。
  - 兩者分開報告。
- 逐 fold 配對差：TabPFN − RF 的 BA（pp）、AUC，以及兩個不一致格（RF only、TabPFN only）的計數。
- 不做顯著性檢定。重複材料與跨 seed 共用的 fold 不是獨立樣本。所有區間都只是描述性的。

## 分層（主要比較的最低支持數）

錯誤率以材料為單位計算：先算每筆材料在 3 個 seed 中被錯分的比例，再對子群取平均（等於 3 個 seed 錯誤率的平均）。同時報告 seed SD。描述性 95% Wilson 區間用子群的唯一材料數 n 計算。

每個分層都同時給兩個數：

- **條件錯誤率**：子群中的錯誤數 ÷ 子群材料數。
- **樣本占比**：子群錯誤數 ÷ 該模型的總錯誤數。

兩者不可混用。一筆多元素材料會同時出現在多個元素或元素族的子群中，所以這些子群彼此重疊，不是獨立的。

主要比較只納入 n ≥ 30 個唯一材料的子群。n < 30 的子群只列在描述性表中，不排名，也不做解讀。

分層定義：

1. 元素數：2、3、4（資料中只有這三種）。
2. 含某元素（presence）。
3. 含某元素族（presence）。元素族對照表寫死在程式 `FAMILIES` 中，每個元素只屬一族：
   - alkali：Li Na K Rb Cs
   - alkaline earth：Be Mg Ca Sr Ba
   - 3d TM：Sc–Zn
   - 4d TM：Y–Cd
   - 5d TM：Hf–Hg
   - lanthanide：La–Lu
   - actinide：Ac–Pu
   - post-transition：Al Ga In Tl Sn Pb Bi
   - metalloid：B Si Ge As Sb Te
   - nonmetal：H C N P O S Se
   - halogen：F Cl Br I
   - 資料中若出現不在表上的元素，程式會停止並報錯。
   - 修訂（2026-12-02 約 01:10，尚未產生任何配對結果）：第一次執行時，程式因資料中有 Xe 而依上一條停止，因此補上 noble gas：He Ne Ar Kr Xe。其他規則不變。
4. 化學系統：排序後的元素集合，也就是 issue #3 的 group。
5. 該材料的元素集合是否出現在同一 `(protocol, fold)` 的 train 中。在 grouped protocol 中，這一項依設計恆為否，只作為核對。
6. 真實標籤（metal / nonmetal）。

## 事後探索（不屬於主要結論）

1. **最近訓練描述子距離**：
   - 132 欄 Magpie 特徵用 `StandardScaler`，只在該 `(protocol, fold)` 的 train 上 fit。
   - 計算每筆 test 材料到 train 的最小歐氏距離。
   - 依 protocol 內距離的四分位數分 4 箱，報各箱錯誤率。
2. **能隙配對**：
   - **key**：用 pymatgen 2026.10.24，取 `Composition(formula).fractional_composition` 的元素原子分率，四捨五入到 12 位，作為組成 key。這和 issue #3 的 `audit_compositions.py` 相同。
   - **分類**：每筆 is_metal 材料依下列規則分類：
     - `matched`：雙方的 key 都唯一，即一對一。
     - `unmatched`：expt_gap 中沒有這個 key。
     - `ambiguous`：expt_gap 中同一個 key 有多筆，無論 gap 是否相同。
     - `duplicate`：is_metal 中同一個 key 有多筆。
   - **標籤衝突**：只在 `matched` 中判定，即 label=metal 但 gap>0，或 label=nonmetal 但 gap=0。衝突樣本另外列出，不進入 gap 分箱。
   - **gap 分箱**：`0`、`0<gap≤0.5`、`0.5<gap≤3`、`gap>3`（單位 eV）。只對不衝突的 matched 子集報告錯誤率與分母。
   - **限制**：原 metal 標籤仍是評分真值。不用 gap 改寫標籤，gap 也不回流任何模型或選模。
3. **元素族 × 錯誤類型交叉表**：只用來描述。

## 案例選擇（固定規則，事前寫成程式）

- **候選池**：official protocol 中，三個 seed 都落在同一類，且該類為 RF only correct、TabPFN only correct 或 both wrong 的材料。選 official 是因為它是 matbench 的標準切分。每個案例另附 grouped protocol 下的一致性欄，只作參考。
- **排序**：
  - RF only correct、TabPFN only correct：依三個 seed 平均的 `|p_TabPFN − p_RF|` 由大到小排序。
  - both wrong：依兩個模型的平均距離門檻 `(|p_RF − 0.5| + |p_TabPFN − 0.5|)/2` 由大到小排序，也就是兩個模型都很有把握卻都錯的優先。這是 issue 中「其餘依預測分歧排序」的具體化：both wrong 類兩個模型同方向錯，分歧量不能表示失敗的嚴重程度。
  - 同分時依 material ID 排序。
- **選取**：每類依排序取 2 筆，共 6 筆，落在 issue 要求的 5–10 筆內。
  - 若某筆的化學系統與已選案例相同，跳到下一名，以涵蓋不同的元素集合。
  - 某類若少於 2 筆，如實記錄。
- 選定後，即使找不到文獻也不換人，該案例記為「未找到同晶相／條件證據」。完整候選清單、每筆的排名，以及沒有入選的原因（排名較後，或化學系統重複）都存成 `case_candidates.csv`。
- **文獻核對**：
  - 優先找原始同行評審研究，並區分實驗與 DFT。
  - DOI 透過 Crossref API 核對標題，並確認論文確實討論這個化學式。
  - 每個案例記錄晶相與量測條件（若論文有報告），並分成「可查證事實」與「推測」兩欄。
  - 不杜撰機制，也不從個案推論整體模型機制。

## 驗證

`verify.py` 不 import 分析程式，直接從原始預測檔重算：

- 四象限計數：每個 `(protocol, seed)` 合計 4,921；
- 各模型的 TP/TN/FP/FN、BA、AUC；
- 與 `paired_predictions.csv.gz`、原始 metrics 及 issue #3 `verified-180/paired_folds.csv` 中 rf 對 tabpfn 的逐 fold ΔBA 互相比對。
