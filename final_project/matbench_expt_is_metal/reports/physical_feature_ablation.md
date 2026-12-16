# Issue #4 物理特徵群組消融結果

事前規格見 [physical_feature_ablation_protocol.md](physical_feature_ablation_protocol.md)。本報告只報告該規格鎖定的完整 scope，沒有縮減組別，也沒有改動 protocol。

**狀態：360/360 外折完成並通過獨立驗算；24/24 組（2 protocol × 2 model × 6 表示）各 3 seeds × 5 folds 齊全。**

## 執行與驗算

| 項目 | 內容 |
|---|---|
| 結果目錄 | [`runs/physical_ablation/colab-20261201/`](../runs/physical_ablation/colab-20261201/) |
| RF 180 折 | Colab CPU，分片 `rf`；ZIP SHA256 `32d143439cc01976059e641dbc86803963f988d4690a5144030150aeda5ca891`，亦保存在 [`colab-rf-20261130`](../runs/physical_ablation/colab-rf-20261130/) |
| TabPFN 180 折 | Colab T4 單一 runtime，`train.py --model tabpfn`；ZIP SHA256 `a15b8eabbbefe11df30ee4645d840b9fe09a9efc2e9dc2444387cbb32573c3bb` |
| 環境 | numpy 2.5.4、pandas 2.3.3、scikit-learn 1.9.1、torch 2.13.0+cu126、tabpfn 10.2.0（`environments/classifier_comparison/uv.lock`） |
| TabPFN 權重 | SHA256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`，worker 每折核對 |
| 切分 | SHA256 `93a0a89401136becb19af0e33d90f6043d7cc16be26606ff74787c91b530dc2b` |
| 資源 | RF 每折 fit+predict 平均 7.1 s（總 wall 46 min）；TabPFN 平均 23.6 s（總 wall 120 min），VRAM 峰值 9.33 GB |

`merge.py` 確認兩分片 manifest 除 `platform` 外一致（同程式 hash、輸入、套件版本），只收 exit 0 且預測 hash 相符的折，各折來源記在 `session_provenance.json`。`verify.py`（不加 `--partial`）不匯入訓練器，重讀原始 ID／標籤與切分，核對每折 ID 順序、標籤、機率範圍、`p>0.5` 決策與 BA/AUC/Brier（誤差 ≤ 1e-12），並以相同 seed／fold 重算配對差：

```text
Verified 360/360 outer folds; 24/24 complete groups
```

Full（A）組在本 run 以同一程式重算，未重用 issue #3 結果。執行中每 10 分鐘把已完成折打包寫入 Google Drive `MyDrive/matbench-issue4/tabpfn-all/` 並讀回核對 SHA256（例：12:24 時 14 折，`dece4b58…bd8b`）；最終 ZIP 由 Drive 下載後在本機重算 SHA256。

## Table 2

BA／AUC／Brier 為 mean ± seed SD（先各 seed 平均五折，再取三 seed 的 SD，ddof=1）。Δ 是同模型、同 protocol、同 seed／fold 相對 Full A 的配對差，格式為 **mean ± seed SD / fold SD**（fold SD 是先跨 seed 平均後五個 fold 的 SD）。ΔBA 單位為百分點（pp）；ΔAUC、ΔBrier 乘以 10³。Brier 越低越好，ΔBrier 為正代表變差。逐折數值見 [`verified_folds.csv`](../runs/physical_ablation/colab-20261201/verified_folds.csv)，本表的機器可讀版為 [`table2.csv`](../runs/physical_ablation/colab-20261201/table2.csv)／[`verified_summary.json`](../runs/physical_ablation/colab-20261201/verified_summary.json)。

| Protocol | Model | Removed | 欄數 | BA | AUC | Brier | ΔBA (pp) | ΔAUC (×10⁻³) | ΔBrier (×10⁻³) |
|---|---|---|---:|---|---|---|---|---|---|
| official | RF | A | 132 | 0.9145 ± 0.0008 | 0.9726 ± 0.0001 | 0.0650 ± 0.0001 | — | — | — |
| official | RF | B | 126 | 0.9144 ± 0.0014 | 0.9726 ± 0.0001 | 0.0651 ± 0.0001 | -0.01 ± 0.22 / 0.14 | +0.06 ± 0.16 / 0.14 | +0.06 ± 0.12 / 0.16 |
| official | RF | C | 102 | 0.9140 ± 0.0004 | 0.9717 ± 0.0001 | 0.0659 ± 0.0001 | -0.05 ± 0.11 / 0.27 | -0.83 ± 0.13 / 0.44 | +0.84 ± 0.18 / 0.50 |
| official | RF | D | 102 | 0.9114 ± 0.0004 | 0.9708 ± 0.0001 | 0.0672 ± 0.0001 | -0.30 ± 0.04 / 0.57 | -1.74 ± 0.06 / 1.16 | +2.13 ± 0.08 / 1.08 |
| official | RF | E | 102 | 0.9146 ± 0.0002 | 0.9725 ± 0.0002 | 0.0647 ± 0.0002 | +0.01 ± 0.08 / 0.24 | -0.09 ± 0.34 / 1.36 | -0.37 ± 0.29 / 1.15 |
| official | RF | F | 120 | 0.9148 ± 0.0006 | 0.9730 ± 0.0001 | 0.0644 ± 0.0002 | +0.03 ± 0.08 / 0.21 | +0.39 ± 0.07 / 0.71 | -0.60 ± 0.05 / 0.71 |
| official | TabPFN | A | 132 | 0.9242 ± 0.0004 | 0.9784 ± 0.0003 | 0.0554 ± 0.0003 | — | — | — |
| official | TabPFN | B | 126 | 0.9251 ± 0.0006 | 0.9776 ± 0.0002 | 0.0560 ± 0.0002 | +0.09 ± 0.09 / 0.34 | -0.81 ± 0.33 / 0.41 | +0.57 ± 0.18 / 0.49 |
| official | TabPFN | C | 102 | 0.9248 ± 0.0002 | 0.9785 ± 0.0001 | 0.0554 ± 0.0002 | +0.06 ± 0.02 / 0.21 | +0.18 ± 0.39 / 0.74 | -0.02 ± 0.25 / 0.60 |
| official | TabPFN | D | 102 | 0.9234 ± 0.0005 | 0.9773 ± 0.0003 | 0.0570 ± 0.0003 | -0.07 ± 0.04 / 0.27 | -1.10 ± 0.41 / 0.87 | +1.54 ± 0.41 / 1.21 |
| official | TabPFN | E | 102 | 0.9244 ± 0.0005 | 0.9787 ± 0.0003 | 0.0552 ± 0.0002 | +0.02 ± 0.07 / 0.29 | +0.29 ± 0.32 / 0.87 | -0.22 ± 0.24 / 0.76 |
| official | TabPFN | F | 120 | 0.9251 ± 0.0006 | 0.9782 ± 0.0006 | 0.0556 ± 0.0007 | +0.09 ± 0.10 / 0.25 | -0.17 ± 0.89 / 0.58 | +0.14 ± 1.08 / 0.95 |
| grouped | RF | A | 132 | 0.9080 ± 0.0008 | 0.9685 ± 0.0000 | 0.0692 ± 0.0001 | — | — | — |
| grouped | RF | B | 126 | 0.9087 ± 0.0015 | 0.9684 ± 0.0001 | 0.0692 ± 0.0001 | +0.07 ± 0.15 / 0.19 | -0.10 ± 0.16 / 0.44 | -0.03 ± 0.07 / 0.45 |
| grouped | RF | C | 102 | 0.9090 ± 0.0015 | 0.9679 ± 0.0001 | 0.0700 ± 0.0001 | +0.10 ± 0.23 / 0.28 | -0.65 ± 0.06 / 0.42 | +0.80 ± 0.20 / 0.83 |
| grouped | RF | D | 102 | 0.9060 ± 0.0007 | 0.9671 ± 0.0002 | 0.0711 ± 0.0002 | -0.20 ± 0.09 / 0.33 | -1.39 ± 0.20 / 0.78 | +1.81 ± 0.23 / 0.77 |
| grouped | RF | E | 102 | 0.9108 ± 0.0021 | 0.9687 ± 0.0001 | 0.0688 ± 0.0001 | +0.28 ± 0.13 / 0.39 | +0.18 ± 0.05 / 1.46 | -0.49 ± 0.08 / 1.30 |
| grouped | RF | F | 120 | 0.9103 ± 0.0005 | 0.9686 ± 0.0002 | 0.0689 ± 0.0002 | +0.23 ± 0.12 / 0.07 | +0.10 ± 0.20 / 0.63 | -0.31 ± 0.22 / 0.53 |
| grouped | TabPFN | A | 132 | 0.9202 ± 0.0007 | 0.9738 ± 0.0004 | 0.0599 ± 0.0003 | — | — | — |
| grouped | TabPFN | B | 126 | 0.9195 ± 0.0012 | 0.9727 ± 0.0003 | 0.0609 ± 0.0003 | -0.07 ± 0.12 / 0.29 | -1.13 ± 0.43 / 0.64 | +1.00 ± 0.59 / 0.53 |
| grouped | TabPFN | C | 102 | 0.9210 ± 0.0004 | 0.9738 ± 0.0002 | 0.0597 ± 0.0001 | +0.07 ± 0.10 / 0.42 | -0.02 ± 0.58 / 0.26 | -0.20 ± 0.42 / 0.84 |
| grouped | TabPFN | D | 102 | 0.9151 ± 0.0005 | 0.9730 ± 0.0002 | 0.0616 ± 0.0004 | -0.51 ± 0.09 / 0.75 | -0.83 ± 0.35 / 1.18 | +1.71 ± 0.49 / 2.07 |
| grouped | TabPFN | E | 102 | 0.9205 ± 0.0021 | 0.9745 ± 0.0001 | 0.0591 ± 0.0003 | +0.03 ± 0.25 / 0.57 | +0.68 ± 0.37 / 1.18 | -0.81 ± 0.11 / 0.97 |
| grouped | TabPFN | F | 120 | 0.9185 ± 0.0011 | 0.9734 ± 0.0004 | 0.0601 ± 0.0006 | -0.17 ± 0.05 / 0.18 | -0.39 ± 0.70 / 0.68 | +0.21 ± 0.85 / 0.90 |

![配對 ΔBA](../runs/physical_ablation/colab-20261201/delta_ba.png)

圖：各組相對同模型 Full A 的配對 ΔBA（pp），以零差為基準。點與短誤差棒為 mean ± seed SD，淡色寬帶為 ± fold SD。由 `src/physical_ablation/figure.py` 從 `table2.csv` 產生。

## 結果

以下是描述性觀察。seed SD 只反映模型隨機性，fold SD 反映切分間變動；五折交叉驗證的訓練集互相重疊，三個 seed 也不是獨立樣本，所以不做顯著性檢定，也不以「落在 SD 內」宣稱等效。

1. **D（未填滿軌域）是唯一在全部四個 protocol × model 組合中 BA、AUC、Brier 三項都變差的組。** ΔBA 為 −0.07 至 −0.51 pp，ΔAUC −0.8 至 −1.7 ×10⁻³，ΔBrier +1.5 至 +2.1 ×10⁻³。ΔBA 的 seed SD 都小於平均差，但 fold SD（0.27–0.75 pp）大於或接近平均差：方向一致，幅度小於切分間變動。
2. **其他組的 BA 變化都在 ±0.3 pp 內，方向不一致。** 例如 E 在 grouped RF 為 +0.28 pp，在 official RF 為 +0.01 pp；F 在 grouped RF 為 +0.23 pp，在 grouped TabPFN 為 −0.17 pp。未觀察到移除 B、C、E、F 帶來穩定的 BA 變化。
3. **C（價電子）主要影響 RF 的機率品質：** 兩種切分下 RF 的 ΔAUC 約 −0.7 至 −0.8 ×10⁻³、ΔBrier 約 +0.8 ×10⁻³，但 BA 幾乎不變；TabPFN 的 C 組三項都接近零。
4. **B（電負度）只在 TabPFN 的機率指標有小幅變差**（ΔAUC −0.8／−1.1 ×10⁻³，ΔBrier +0.6／+1.0 ×10⁻³），BA 沒有一致方向；RF 的 B 組三項都接近零。
5. **TabPFN 在所有 12 個 protocol × 表示組合的 BA 都高於 RF**（official +0.97 至 +1.20 pp、grouped +0.82 至 +1.22 pp），這是模型間的絕對差，與消融的配對差無關。

## RF 與 TabPFN 的敏感性

兩模型都對 D 最敏感，且都是三項指標同向變差。差異在於：RF 對 C 的機率品質較敏感，TabPFN 對 B 較敏感；grouped 切分下 TabPFN 移除 D 的 BA 下降（−0.51 pp）大於 RF（−0.20 pp），official 切分則相反（TabPFN −0.07、RF −0.30 pp）。各組欄數不同（102–126 欄），TabPFN 的內部前處理與注意力也會隨欄數改變，因此兩模型的敏感性差異不能只歸因於物理資訊。

## Official 與 grouped 的差異

Full A 的 BA 在 grouped 切分下比 official 低約 0.4–0.7 pp（RF 0.9145 → 0.9080，TabPFN 0.9242 → 0.9202），與 issue #3 相同方向：把相似組成分到同一折後，外推較難。消融的配對差在 grouped 下普遍較大、方向也較分散（例如 RF 的 E、F 在 grouped 為 +0.2–0.3 pp，official 約 0）。grouped 仍是同一份資料上的探索性驗證；官方測試折先前已被查看。

## 物理解讀（假說層級）

- **未填滿軌域（D）：** 金屬性與費米能附近是否有部分填滿的能帶相關，元素層級的未填滿 d／p 電子數可能是部分填滿能帶的粗略代理，這與 D 組移除後一致變差相符。但事前代理稽核顯示 D 是最難由保留欄重建的組（R² 中位數 0.898、最小 0.136），所以 D 的下降也可能只是它含較多「無代理」的資訊；這兩種解釋無法由本實驗區分。
- **電負度（B）：** 電負度差反映電子轉移與離子性，離子化合物多為絕緣體。B 移除後 BA 不變，與事前稽核中 B 的六欄都能以 R² ≥ 0.966 由保留欄重建一致。結果只表示在其餘欄位保留時，電負度欄沒有額外預測資訊，不表示電負度與金屬性無關。
- **價電子（C）、週期位置（E）、尺寸／體積（F）：** 三組都有高相關的跨組代理（例如 `Column`↔`NpValence` |r| 1.000、`Row`↔`CovalentRadius` 0.909），移除後 BA 沒有一致變化屬預期內；C 對 RF 機率品質的小幅影響可能來自 RF 每次分裂的候選欄數固定為 11，欄位組成改變會影響樹的結構。

## 限制

- 只用 composition-only 的 Magpie 統計量；沒有結構、能帶或外部物性資料。結果不能推論模型學到特定電子物理機制，ablation 不是因果證明。
- 欄位之間高度冗餘，移除一組後其他組可部分重建（見事前 proxy audit 與 correlation audit）；未下降不代表該性質不重要。
- 各組移除欄數不同（6–30 欄），ΔBA 大小不能直接排序物理性質重要性。
- 每種表示只做一次分組，沒有測試不同分組方式或組合移除。
- 只有一個 grouped 切分方案與三個 seed；SD 描述變動，不構成獨立樣本的信賴區間。
- **事前測試偏差：** 規格提交前曾查看 official／RF／B／seed 5910／fold 0 的外測 BA（0.911616，見 [preprotocol-smoke](../runs/physical_ablation/preprotocol-smoke/)）。該折未納入或用來調整設定，但不能宣稱所有消融外測都在規格固定前未查看。本 run 的同一折 BA 由完整程式重算。

## 重跑

見 [`src/physical_ablation/README.md`](../src/physical_ablation/README.md)。TabPFN 180 折實際使用的 notebook 為 [`analyses/physical_ablation_tabpfn_colab.ipynb`](../analyses/physical_ablation_tabpfn_colab.ipynb)（單一 T4 runtime、不含 SSH）。本機合併、驗算與作圖：

```bash
python final_project/matbench_expt_is_metal/src/physical_ablation/merge.py --output final_project/matbench_expt_is_metal/runs/physical_ablation/colab-20261201 issue4-rf.zip issue4-tabpfn-all.zip
python final_project/matbench_expt_is_metal/src/physical_ablation/verify.py --output final_project/matbench_expt_is_metal/runs/physical_ablation/colab-20261201
python final_project/matbench_expt_is_metal/src/physical_ablation/figure.py --output final_project/matbench_expt_is_metal/runs/physical_ablation/colab-20261201
```

## AI 使用

Codex 與 Claude 協助程式、Colab 操作、合併驗算與報告整理。所有數字來自逐折預測檔，經 `verify.py` 獨立重算；物理解讀是假說，不是本實驗的結論。
