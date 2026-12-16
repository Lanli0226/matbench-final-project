# Issue #5：RF 與 TabPFN 錯分材料配對分析

事前規格：[paired_error_analysis_protocol.md](paired_error_analysis_protocol.md)。規格檔有以下三個版本：

- **初版**：第一次執行前算出 SHA256 `a0607f9a…c121`。
- **兩次內容修訂**：補上 noble gas 族、放寬 Brier 容差，都在產生任何配對結果之前完成。
- **最終版**：看到結果後，把兩個修訂註記上原本估計的時間改成「約 01:10」，只改了時間文字，規則沒有變動。最終 SHA256 為 `5fa3ef1c…be97`，與 manifest 記錄相同。

所有產物：[runs/paired_error_analysis/v1-20261202](../runs/paired_error_analysis/v1-20261202/)，輸入與輸出的 hash 記在 `manifest.json`。

本分析不訓練任何模型，只讀既有的 out-of-fold 預測：

- official：issue #3 之前的 Colab T4 run `colab-t4-20261126`。
- grouped：issue #3 的 `verified-180`。

兩個 protocol 都用 RF fixed 與 TabPFN fixed，seeds 為 5910、5911、5912。兩個 protocol 都只有一組 5-fold 切分，三個 seed 共用，只有模型的 random_state 不同。

## 執行與驗證

| 檢查 | 結果 |
|---|---|
| 輸入 hash（原始資料、特徵、官方切分、`splits.json`、expt_gap、60 個預測檔） | 全部相符 |
| fold 歸屬：預測檔與切分檔逐筆比對 | 60/60 folds 一致 |
| 由逐筆預測重算 confusion、BA、AUC、Brier，與原始 metrics 比對 | confusion 完全相同；BA、AUC 差 0；Brier 最大差 4.9e-9（official TabPFN CSV 只存約 10 位有效數字，見規格修訂） |
| RF⋈TabPFN join | 6/6 組 `(protocol, seed)` 都是 4,921 個唯一 ID 的一對一配對，fold 與 target 一致 |
| 四象限合計 | 6/6 組都是 4,921 |
| 獨立重算 `verify.py`（不 import 分析程式） | `Verified 6/6 protocol-seed groups`；逐 fold ΔBA 與 issue #3 `paired_folds.csv` 的最大差 4.4e-16 pp |

issue #3 的 official rf/tabpfn 折是重用同一批預測（`verified_folds.csv` 中 `outer_reused=True`），所以兩者數值一致只代表預測沒有被替換，不能算是獨立重跑的印證。grouped 的比對則確認本分析重算出的 ΔBA 與 issue #3 的報告一致。

## 結果

### 四象限與 confusion

每個 seed 有 4,921 筆材料，下表列出各類的材料數：

| protocol | seed | both correct | RF only correct | TabPFN only correct | both wrong |
|---|---:|---:|---:|---:|---:|
| official | 5910 | 4,447 | 56 | 101 | 317 |
| official | 5911 | 4,445 | 51 | 101 | 324 |
| official | 5912 | 4,440 | 62 | 110 | 309 |
| grouped | 5910 | 4,390 | 74 | 137 | 320 |
| grouped | 5911 | 4,401 | 71 | 131 | 318 |
| grouped | 5912 | 4,390 | 79 | 136 | 316 |

![四象限](../runs/paired_error_analysis/v1-20261202/quadrants.png)

逐 fold 配對差（TabPFN − RF）如下。fold SD 取自 15 個 `(seed, fold)`，seed SD 取自 3 個 seed 平均，皆為 ddof=1：

| protocol | ΔBA (pp) | ΔAUC | RF only correct／fold | TabPFN only correct／fold | 淨修正／fold |
|---|---|---|---|---|---|
| official | +0.97（seed SD 0.05／fold SD 0.32） | +0.0058（0.0004／0.0010） | 11.3 | 20.8 | +9.5（0.50／3.18） |
| grouped | +1.22（0.06／1.04） | +0.0052（0.0005／0.0015） | 14.9 | 26.9 | +12.0（0.60／10.28） |

三個 seed 平均的 confusion 計數：

| protocol / model | FP | FN |
|---|---:|---:|
| official / RF | 193.7 | 227.0 |
| official / TabPFN | 171.7 | 201.3 |
| grouped / RF | 217.3 | 235.3 |
| grouped / TabPFN | 196.7 | 196.0 |

TabPFN 的 FP 和 FN 都比 RF 少。另見 [confusion.png](../runs/paired_error_analysis/v1-20261202/confusion.png) 與 `confusion_by_seed.csv`。

- **兩個模型的差異：** TabPFN 修正的錯誤約是它新增錯誤的 1.85 倍（official 20.8 vs 11.3）。不過 RF 仍有約 1/3 的「只有一方對」材料比 TabPFN 好，所以 TabPFN 並不是 RF 的嚴格改進。
- **共同失敗：** 兩模型都錯的材料約占 6.4%（official 317／4,921）。
  - 這比任何一方獨有的錯誤多 3–6 倍，而且很穩定：official 中以 both wrong 為主的 313 筆材料，有 293 筆三個 seed 都錯；grouped 為 296/318。
  - 兩個 protocol 中都三個 seed 皆錯的材料有 240 筆。
  - official 的 both wrong 偏向 FN（金屬判成非金屬，171.7 vs FP 145.0），grouped 則各半（158.7 vs 159.3）。

### 化學分層

以下錯誤率是 3 個 seed 平均的條件錯誤率。主要比較只納入 n ≥ 30 個唯一材料的子群。區間是描述性 95% Wilson 區間，不是檢定。子群互相重疊，一筆材料可同時屬於多個元素族。

![元素族錯誤率](../runs/paired_error_analysis/v1-20261202/family_error_rate.png)

- **元素數：** 二元化合物最難。official 中，RF／TabPFN 的錯誤率在二元為 12.7%／11.9%、三元 7.7%／6.8%、四元 6.3%／5.0%。both wrong 比例在二元為 10.2%，四元為 4.4%。
- **元素族：** 含鹵素（F Cl Br I，n=409）與含 H C N P O S Se（表中的 nonmetal 族，n=2,826）的材料，在兩個 protocol 都是錯誤率最高的兩群。
  - 鹵素族的錯誤集中在金屬：RF 對其中的金屬有 22.6% 判成非金屬（FN），TabPFN 為 15.2%（official）。
  - nonmetal 族涵蓋多數材料：它的錯誤占 RF 全部錯誤的 69%（樣本占比），但條件錯誤率只有 10.3%。這兩個數字不可混用。
- **TabPFN 不一定比 RF 好：** 多數元素族中 TabPFN 錯誤率不高於 RF，但有例外：
  - 元素族：grouped 的 actinide（n=125，7.7% → 9.1%）與 post-transition（6.0% → 6.2%）。
  - 單一元素：TabPFN 錯誤率比 RF 高 1 pp 以上的，official 有 Gd、Re、Tb、Th、Ti、Tl，grouped 有 Cr、Gd、Ru、Tb、Th、Tl、W。這些多是 n=48–162 的小子群，區間與 RF 重疊。
- **單一元素錯誤率最高：** H（n=66）。official 中 RF 20.7%、TabPFN 15.7%，grouped 中 RF 23.2%、TabPFN 14.1%。
- **訓練折是否見過同一化學系統（official）：**
  - 見過的 1,450 筆：RF 6.8%、TabPFN 6.7%，幾乎相同。
  - 沒見過的 3,471 筆：RF 9.3%、TabPFN 7.9%。

  TabPFN 的優勢集中在訓練折沒見過的化學系統。grouped 依設計全部未見過，RF 9.2%、TabPFN 8.0%。
- **化學系統（排序後的元素集合）：** 沒有任何一個化學系統達到 n ≥ 30，所以只有描述性表。
- **最近訓練描述子距離（事後探索）：** 距離最近的四分位（Q1）錯誤率最低（約 4.5–4.9%）。但趨勢不是單調的：official 錯誤率最高的是 Q3（RF 11.2%），Q4 反而較低。

### 能隙配對（事後探索）

[join_audit.json](../runs/paired_error_analysis/v1-20261202/join_audit.json) 以 pymatgen 2026.10.24 的組成 key 配對：

| 狀態 | 筆數 | 說明 |
|---|---:|---|
| matched | 4,597 | 一對一 |
| unmatched | 316 | 315 筆為非金屬，1 筆為金屬 |
| ambiguous | 0 | — |
| duplicate | 8 | 4 組相同組成 |
| 標籤衝突 | 0 | matched 中 |

8 筆 duplicate 列在 `gap_duplicate.csv`，其中 Cu1.8S1（非金屬）與 Cu9S5（金屬）組成相同但標籤相反。這和 issue #3 composition audit 找到的 1 組衝突是同一件事。

matched 中沒有任何標籤衝突，表示 expt_is_metal 的標籤與 expt_gap 的「gap = 0」完全一致。因此 gap 分組並不是獨立的物理證據：它和標籤來自同一資料來源，不能用來驗證標籤。

![能隙分組錯誤率](../runs/paired_error_analysis/v1-20261202/gap_error_rate.png)

| gap bin | n | official RF／TabPFN | grouped RF／TabPFN |
|---|---:|---|---|
| 0（金屬，錯誤即 FN） | 2,449 | 9.2%／8.2% | 9.6%／8.0% |
| 0 < gap ≤ 0.5 eV | 272 | 10.8%／10.2% | 10.9%／9.8% |
| 0.5 < gap ≤ 3 eV | 1,443 | 6.9%／6.6% | 8.0%／8.0% |
| gap > 3 eV | 433 | 9.6%／7.0% | 10.8%／7.9% |

- **小能隙：** 0 < gap ≤ 0.5 eV 的非金屬錯誤率最高，符合「靠近金屬邊界較難」的直覺，但區間與其他各組重疊。
- **整體趨勢：** 錯誤率不隨 gap 單調變化。gap > 3 eV 的 RF 錯誤率也很高，TabPFN 在此組改善最多（−2.6 pp）。
- **解讀範圍：** 這些只是關聯，不構成機制。

### 代表案例

依事前規則選取：

- 候選：official protocol 中三個 seed 落在同一類的材料。
- 每類取 2 筆，化學系統不重複。
- 選定後即使找不到文獻也不換。

完整候選清單共 403 筆：RF only correct 39、TabPFN only correct 71、both wrong 293，存在 `case_candidates.csv`，每筆附排名與沒有入選的原因。

文獻核對結果存在 `case_literature.csv`（SHA-256 見[執行紀錄清單](../../results/run_files.csv)）。每個 DOI 都用 Crossref API 核對過標題與作者。

| 類別 | 材料 | 真實標籤 | p_RF／p_TabPFN（3 seeds 平均） | grouped 同類 | 文獻 | 可查證事實 | 推測／未知 |
|---|---|---|---|---|---|---|---|
| RF only | MnS | 金屬 | 0.564／0.154 | 是（不穩定） | 實驗：[Terasawa 1980](https://doi.org/10.1088/0022-3719/13/30/024) | α-MnS 是反鐵磁體，光吸收邊 3.33 eV | 標籤與 α-MnS 不符，疑似標籤問題；RF「答對」標籤不代表物理上正確 |
| RF only | RbTbSe2 | 非金屬（2.5 eV） | 0.346／0.754 | 是 | 合成與結構：[Deng 2002](https://doi.org/10.1021/ic020324j) | 已合成的層狀 RbLnSe2，有結構與物性報告 | 2.5 eV 是否出自此文未核對全文；TabPFN 判成金屬的原因未知 |
| TabPFN only | Cu(IrS2)2 = CuIr2S4 | 金屬 | 0.160／0.692 | 是 | 實驗：[Furubayashi 1994](https://doi.org/10.1143/JPSJ.63.3333)、[Radaelli 2002](https://doi.org/10.1038/416155a) | 室溫為金屬，約 230 K 發生金屬–絕緣體轉變，低溫相有 Ir3+/Ir4+ 電荷序 | 標籤取決於量測溫度；資料未註明溫度 |
| TabPFN only | PrSmO2 | 金屬 | 0.361／0.862 | 是 | 未找到 | — | 未知；不推論機制 |
| both wrong | In11Cu9Se20 | 金屬 | 0.000／0.001 | 是 | 未找到 | official 訓練折中有同一 Cu–In–Se 化學系統 | 未知 |
| both wrong | La4In5S13 | 金屬 | 0.007／0.006 | 是 | 僅結構：[Gulay 2008](https://doi.org/10.1016/j.jssc.2008.06.037) | 實際相為非整比的 Ln4−xIn5−yS13，In 位置無序 | 沒有找到輸運或能隙量測，標籤無法核對 |

- 6 個案例中，有 3 筆找到同組成的同行評審研究，其中 CuIr2S4 與 MnS 有直接的電子性質量測。
- 另有 1 筆只有結構資料，2 筆找不到。
- 兩個 both wrong 案例兩模型都很有把握地判成非金屬（p < 0.01）。我們只能說「標籤為金屬、模型一致判為非金屬、找不到能核對標籤的量測」，不能判斷是標籤錯誤還是模型失敗。
- 個案不能用來推論模型的整體機制。

## RF 與 TabPFN 的差異：解讀邊界

- **可以說：** 在相同材料、fold 與 seed 下，TabPFN 修正的 RF 錯誤比它新增的多，兩個 protocol 都成立。優勢主要出現在訓練折沒見過的化學系統，以及含 H、鹵素或鹼土金屬的材料。這些都是關聯性的描述。
- **不能說：** TabPFN 學到了特定的電子機制。輸入只有 composition-only 的 Magpie 特徵，無法區分晶相、溫度或量測條件。CuIr2S4（隨溫度變化）與 MnS（隨晶相變化）就是這種限制的實例。
- **共同失敗的原因：** 約 300 筆材料穩定地兩模型都錯，可能來自標籤不確定、組成相同但物性不同，或特徵不足。本分析無法分辨這三者。

## Limitations

- tuned RF（issue #3）不納入。issue 只把它列為可選的額外對照，而主配對已依規格固定為 fixed 模型。
- 錯誤率的 seed SD 只反映模型隨機性：fold 是共用的，所以它不是抽樣誤差。Wilson 區間假設材料獨立，但重疊的子群不是獨立的。本分析不做顯著性檢定。
- gap 資料與標籤同源，沒有標籤衝突並不證明標籤正確。另有 316 筆找不到對應，其中 315 筆是非金屬，所以 gap 子集的組成與全體不同。
- 文獻核對只做到標題、摘要與搜尋可得的資訊。RbTbSe2 的 gap 值與 La4In5S13 的電性沒有核對到原文全文。
- `case_literature.csv` 是人工整理，在 `analyze.py` 產生 manifest 之後才加入，所以不在 manifest 的 outputs 裡。
- 只分析三個 seed，fold 與切分各只有一組。

## 發現的資料問題（不修改原資料）

- **Cu1.8S1 與 Cu9S5：** 組成相同，標籤相反。issue #3 已記錄。
- **MnS：** 標籤為金屬，expt_gap 為 0 eV，但 α-MnS 實驗光吸收邊為 3.33 eV，疑似標籤錯誤或晶相不明。
- **影響範圍：** 各 1 筆材料（< 0.03%），不改變整體 BA 結論。這兩筆沒有修改，也沒有剔除，留待另開獨立 issue 追蹤。

## 重跑

在 repo 根目錄用 uv 固定版本執行。v1 是在本機 `.venv` 中產生的，套件版本與下列指令相同，重現結果見下方說明：

```bash
uv run --system-certs --isolated --no-project --python 3.12 --with numpy==2.5.4 --with pandas==2.3.3 --with scikit-learn==1.9.1 --with pymatgen==2026.10.24 --with matplotlib==3.11.2 python -X utf8 final_project/matbench_expt_is_metal/src/paired_error_analysis/analyze.py --output <new-run-directory>
uv run --system-certs --isolated --no-project --python 3.12 --with numpy==2.5.4 --with pandas==2.3.3 --with scikit-learn==1.9.1 --with pymatgen==2026.10.24 --with matplotlib==3.11.2 python -X utf8 final_project/matbench_expt_is_metal/src/paired_error_analysis/verify.py --output <new-run-directory>
```

完整分析約需 3 分鐘。輸出目錄不得事先存在。

重現核對（2026-12-02）：用上面固定版本的 uv 指令，另外在新目錄重跑一次 analyze 與 verify：

- `verify.py` 通過。
- manifest 中 18 個資料輸出有 16 個 SHA256 完全相同。
- 另外 2 個 `.csv.gz`（`paired_predictions`、`material_consistency`）解壓後內容完全相同，只有 gzip 標頭裡的時間戳不同。
- 4 張 PNG 的 SHA256 也相同。

## AI 使用揭露

以下工作由 Claude（Anthropic）在使用者指示下完成：撰寫事前規格、分析與驗算程式、執行計算、搜尋文獻、以 Crossref 核對 DOI、撰寫本報告。

所有數字都由程式從保存的預測重算，並經獨立的 `verify.py` 核對。文獻內容以 Crossref 中繼資料與摘要為準，案例表中標為「未核對全文」的部分沒有核對到原文全文。
