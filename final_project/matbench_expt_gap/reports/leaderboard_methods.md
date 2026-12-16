# matbench_expt_gap 排行榜：前處理與模型整理

查閱日期：2026-11-21。已在實際瀏覽器核對[官方 Individual Task Leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/)，目前有 14 個項目。以下分數是網站公布的五折平均 MAE，單位 eV，越小越好；不是本次重新訓練的結果。

本任務以 **4,604 筆材料的化學組成**預測**實驗能隙**，沒有提供晶體結構。前處理應區分「官方已整理的資料集」、「模型的輸入表徵」及「各訓練折內的清理／轉換」，不能把它們混為一談。以下以官方提交說明、保存的 fold parameters、程式碼及作者倉庫為依據；沒有足夠證據的地方明列限制。

## 1. 排行榜總覽

| 排名 | 方法 | MAE（eV） | 輸入與前處理 | 模型與訓練重點 |
|---:|---|---:|---|---|
| 1 | [XStack][s1] | 0.2773 | Composition → Magpie、元素原子分率、額外 matminer／Oliynyk 組成描述子；每次訓練內擬合中位數填補 | 多種樹模型、核模型、kNN、MLP 專家做 stacking；含零／正能隙 hurdle 專家 |
| 2 | [Darwin][s2] | 0.2865 | 原始化學式轉問答文字，數字能隙轉文字答案 | 科學領域預訓練的 LLaMA-7B；微調時混合四個 Matbench 任務的訓練例 |
| 3 | [Ax/SAASBO CrabNet v1.2.7][s3] | 0.3310 | 元素向量與原子分率的編碼；保存結果中各折選 mat2vec 或 one-hot | CrabNet attention 網路；SAASBO 調整 23 個超參數；內層五折評分 |
| 4 | [MODNet v0.1.12][s4] | 0.3327 | Composition → matminer 組成描述子 → relevance–redundancy 特徵選擇 | 前饋神經網路集成；結果匯入作者 v0.4.0 歸檔，調參版本說明有不一致，見下文 |
| 5 | [CrabNet][s5] | 0.3463 | 化學式 → 元素身分及分率編碼；公式字串直接保留 | Transformer 型組成 attention；每個外層訓練折再留 25% 驗證 |
| 6 | [MODNet v0.1.10][s6] | 0.3470 | matminer 描述子與 relevance–redundancy 特徵選擇 | 舊版 MODNet；官方描述對本小資料任務使用巢狀 grid search |
| 7 | [Ax+CrabNet v1.2.1][s7] | 0.3566 | 各折保存結果選 mat2vec 或 one-hot，搭配分率編碼 | 一般 Bayesian optimization 調整 CrabNet，而非 SAASBO |
| 8 | [Ax(10/90)+CrabNet v1.2.7][s8] | 0.3632 | 五折保存的最佳設定均選 one-hot，而非 mat2vec | 10 次 Sobol 初始化、90 次 Bayesian optimization，內層五折 |
| 9 | [AlchemBERT][s9] | 0.3746 | 化學式轉自然語言描述，加性質／單位指令；BERT tokenizer、padding／截斷至 512 | BERT-base-cased＋線性迴歸頭；此任務未啟用 Yeo–Johnson 轉換 |
| 10 | [CrabNet v1.2.1][s10] | 0.3757 | 明確固定 mat2vec 元素向量與分率編碼 | 固定預設參數的 CrabNet；作為 Ax 調參版本的基準 |
| 11 | [AMMExpress v2020][s11] | 0.4161 | 自動組成特徵、缺失值清理、相關性與樹重要度縮減；再由 AutoML 選管線 | TPOT 搜尋；五折實際模型包含 GradientBoosting、ExtraTrees、RandomForest |
| 12 | [RF-SCM/Magpie][s12] | 0.4461 | **此任務只用 Magpie**；依原子比例計算元素性質統計，處理缺值 | 500 棵樹的 RandomForest；不做超參數搜尋或特徵縮減 |
| 13 | [gptchem][s13] | 0.4544 | 化學式文字經 GPTRegressor 格式化為文字問答；不先算 Magpie | LIFT 微調 GPT-3 ada；作者腳本設 8 epochs、learning-rate multiplier 0.02 |
| 14 | [Dummy][s14] | 1.1435 | 不使用組成特徵 | 每折預測該訓練折的平均能隙；用作最低基準 |

注意：不同方法可能使用預訓練資訊、額外任務標籤或不同搜尋預算。這張表重現排行榜，不能解讀成所有方法只換模型、其他條件完全相同。

## 2. 與零／非零分組最相關：XStack

XStack 的目前版本實際包含 **hurdle（兩階段）專家**：

1. 在訓練資料上，以 `gap > 0` 建立分類標籤，訓練分類器。
2. 只對同一訓練資料中的正能隙材料，訓練能隙迴歸器。
3. 測試時由分類器輸出的機率 `p` 與正值迴歸預測 `r` 組合，例如 `p × r`，或 `p ≥ 0.5` 才輸出 `r`，否則輸出 0。

這與先前的零／非零 EDA 有直接關聯，但**測試時不能用真實能隙先分組**；也不是拿另一份 `matbench_expt_is_metal` 的標籤直接當此任務分類答案。[實作][hurdle]

其他前處理與模型細節：

- 基礎表徵包括 Magpie、元素分率，以及 Stoichiometry、ValenceOrbital、IonProperty、BandCenter、AtomicOrbitals 等。較大特徵集合再加入其他組成描述子與 CBFV Oliynyk 統計。[特徵程式][xfeatures]
- 描述子缺值在每個實際訓練子集內以中位數填補；沒有把全部資料的中位數拿來填訓練／測試。[填補實作][ximpute]
- 專家包含 LightGBM、XGBoost、CatBoost、ExtraTrees、kernel ridge、kNN、MLP 與 hurdle。不同專家有各自的縮放：例如 MLP 的 quantile-to-normal 特徵轉換及 target 標準化；沒有全模型統一的 `log(gap)`。[專家定義][xexperts]
- 權重受限為非負且總和為 1，以 MAE/L1 做 stacking；使用官方外層五折及訓練折內的五折 cross-fitting。[訓練流程][xpipeline]
- 保存結果的五個 gap folds 都選到 `hurdle=on` 的候選專家集合。但 fold parameters 未保存完整 stacking 權重，**不能斷言每個 hurdle 專家在每折都有非零權重**。

**比較限制**：目前上榜版本排除外部 MP DFT 特徵與跨任務標籤；作者也披露舊版曾使用 DFT 特徵、看過官方測試分數，且舊版已撤回。因此不能把目前 0.2773 當作從未接觸過測試結果的全新獨立驗證；先前更低的撤回分數也不應混入本表。[版本與實驗歷史][xdisclosure]

## 3. 三條主要表徵路線

### A. 人工組成描述子：RF、AMMExpress、MODNet、XStack

共同想法是將化學式轉成固定長度數值特徵，例如原子序、電負度、熔點、價電子數、週期表族／週期等元素性質的組成統計。**這比單純的元素出現次數更豐富，但仍不需要晶體結構。**

**RF 基準**：名稱雖有 SCM，對 `expt_gap` 只有 Magpie。官方說明為缺失比例超過 1% 的特徵不保留，使用訓練資料平均值處理可填補值；程式也明列 `DataCleaner(feature_na_method="mean", max_na_frac=0.01, na_method_fit="drop", na_method_transform="mean")`。實際 fit/transform 的丟棄與填補行為須尊重該歷史版本，不能簡化為「沒有清理資料」。模型為 500 棵 RF，`FeatureReducer(reducers=[])`，不調參。[RF 程式][rfcode]

**AMMExpress**：不是固定一個神經網路，而是「自動特徵 → 清理 → 縮減 → TPOT」。提交 notebook 記錄 `max_na_frac=0.1`、`feature_na_method="drop"`、樣本缺失值的 fit/transform mean 規則，縮減器為 `corr` 與 `tree`。保存結果可讀出：

| 外層 fold | reducer 後特徵數 | AutoML 管線中的額外處理 | 最終迴歸器 |
|---|---:|---|---|
| 0 | 46 | SelectFwe、StandardScaler | GradientBoostingRegressor |
| 1 | 51 | SelectFwe、OneHotEncoder | GradientBoostingRegressor |
| 2 | 54 | VarianceThreshold、RobustScaler | ExtraTreesRegressor |
| 3 | 45 | SelectPercentile、OneHotEncoder | GradientBoostingRegressor |
| 4 | 43 | VarianceThreshold、MaxAbsScaler | RandomForestRegressor |

此處 43–54 是 reducer 後數量，後續 SelectFwe 等仍可能再減少特徵；不是保證最終估計器一定收到同樣多個特徵。以上是保存的 pipeline 描述，沒有在本次重跑。[原始結果][ammresults]、[notebook][ammcode]

**MODNet**：先用 matminer 產生大量組成描述子，再以與目標的相關資訊及特徵間冗餘選特徵，送入較小的前饋神經網路／集成。作者歷史 notebook 展示過 HOMO/LUMO 類別轉數字、元素名稱轉原子序及 `inf/NaN → 0`；版本固定的 runner 亦列出 `xscale="minmax"`，但不能把示例中的每個細節當作保存分數的完整逐折 pipeline。[歷史 notebook][modnb]、[runner][modrunner]

**MODNet 版本限制**：官方提交的 v0.1.12 描述仍寫小任務使用 grid search，但它匯入的 v0.4.0 歸檔說明寫「所有任務使用 GA」；歷史程式與 notebook 又保留不同訓練路徑。可以確認「描述子＋特徵選擇＋MODNet 集成」，不能只看排行榜摘要就斷定這個分數使用哪套完整搜尋／縮放設定。[官方提交說明][s4]、[作者 v0.4.0 歸檔][modarchive]。本地 `run.py` 自稱示意腳本，不能直接當作該歷史成績的可重現入口。

### B. 元素集合的 attention：CrabNet 系列

CrabNet 將化學式拆成元素身分與正規化原子分率。元素可用 mat2vec、one-hot 等表徵；分率另外經線性與對數尺度編碼，保留少量摻雜資訊，再送進 Transformer attention。不是把原始化學式當一般句子，也不是先把所有元素壓成一組 Magpie 平均值。[原始論文][crabpaper]

- 原始 CrabNet notebook：化學式若已是字串就保留；外層訓練資料打亂後，再抽 25% 作驗證，固定 `random_state=7`，沒有在可見入口刪除零能隙。[原始 notebook][crabcode]
- v1.2.1 固定基準：mat2vec、`d_model=512`、3 層、4 heads、40 epochs。這是特定提交的設定，不代表所有 CrabNet 版本一樣。[固定參數 notebook][crab121]
- Ax/SAASBO：搜尋 23 個參數，10 次 Sobol＋90 次 SAASBO，每次以內層五折平均 MAE 評分。保存結果中 fold 0/2/4 選 mat2vec、fold 1/3 選 one-hot，五折 loss 均為 RobustL1。[搜尋空間][saasspace]、[內層評分][saasinner]、[保存參數][saasresults]
- Ax(10/90) 保存的五折最佳 `elem_prop` 全為 one-hot；不能把所有調參版 CrabNet 一律稱為 mat2vec 模型。[保存參數][axresults]

在這些可見提交入口，沒有另訓練「只用正能隙資料」的獨立迴歸器；這與 XStack 明確的 hurdle 設計不同。此觀察不等於逐一證明所有外部 CrabNet 套件版本的內部輸出機制完全相同。

### C. 化學式文字：Darwin、AlchemBERT、gptchem

**Darwin**：將原始化學式配上能隙問題，數字標籤轉文字答案，使用科學領域預訓練的 LLaMA-7B 微調；不先產生 Magpie。可見 gap converter 沒有縮放、power transform 或零值篩除。[問答轉換][darwinprep]

它的 runner 每折混合 `expt_gap`、`expt_is_metal`、`steels`、`glass` 四個任務的訓練例，再做指令微調。因此它是**額外任務標籤＋預訓練模型**的資料設定，不是單純用 gap 任務換一個估計器。是否有跨任務相同組成落入另一任務測試資料，需要另外審計；這裡不把靜態觀察直接當成已證實的洩漏。[多任務訓練入口][darwinrun]。外部 evaluator 的數字解析／失敗回退規則本次未確認。

**AlchemBERT**：化學式先寫成自然語言組成描述，加上性質／單位指令；tokenizer 看 `instruction + input`，標籤另存。BERT-base-cased 的 first-token 向量接線性 `768 → 1` 迴歸頭，訓練用 MSE、驗證看 MAE。`expt_gap` 設定為普通 regression、Yeo–Johnson=False；程式雖有可選分類迴歸 gate，不能因此宣稱此任務用了該 gate。[架構與限制][alchemreadme]、[任務設定][alchemconfig]

其原始 checkpoints／訓練 logs 與精確模型 revision 不完整；公開產生器寫 v2，歷史訓練器讀 v1，故自然語言生成細節仍有歷史來源限制。不能把新的重跑工具當作已重現舊分數的證據。

**gptchem**：以化學式文字為輸入，透過 GPTRegressor 微調 GPT-3 ada，模型直接輸出數字文字；不是使用數值描述子。作者實際腳本可確認 8 epochs、learning-rate multiplier=0.02、`max_tokens=10`。精確 prompt、數字格式與解析細節由當時套件處理，提交未固定完整依賴版本，不能從目前套件預設反推全部歷史前處理。[作者訓練程式][gptcode]

## 4. 對目前分析最有用的結論

1. **零／非零分組值得作為模型設計問題**：XStack 已有相應 hurdle 實作。但資料探索分組與測試時的可部署 gate 不同，後者只能使用訓練標籤建立分類器。
2. **元素與週期表族分布是理解資料的工具，未必就是最終特徵**：榜上主流表徵是組成描述子、元素集合 attention 或化學語言。
3. 若要做後續比較，可分成「Magpie＋RF 基準」、「描述子＋特徵選擇／集成」、「CrabNet」、「零值分類＋正值迴歸」幾個受控實驗；這是本次來源整理後的建議，**不是已驗證哪個方法最適合本地資料的結果**。
4. 仍應保留官方外層五折，清理、縮放、選特徵、調參與分類門檻都只在外層訓練資料內完成。不要先用真實測試能隙分組，也不要直接混入另一任務的標籤而忽略樣本重疊。

## 5. 來源與查證範圍

- 排名與分數：當次實際瀏覽的官方頁面；與本地排行榜表格 14 列一致。
- 本地提交程式與結果：官方 `materialsproject/matbench` 的 `2d69448adcdad77c074ffb87619e17ac14366f39`；下面以固定 commit 連結鎖定來源。
- CrabNet 各折 embedding、AMMExpress 每折 pipeline、XStack hurdle 候選：讀取 `results.json.gz` 保存參數，未執行其中的模型或載入 pickle。
- 額外核對作者 MODNet v0.4.0 固定版本、gptchem 作者實際腳本與 CrabNet 原始論文。版本不一致及未知處已保留，未自行補成確定事實。
- 未重訓或重算排行榜分數，未進行完整資料洩漏審計，未檢查所有外部 checkpoint／套件內部實作。此文件未 commit／push。

[s1]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_XStack/
[s2]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_darwin/
[s3]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_Ax_SAASBO_CrabNet_v1.2.7/
[s4]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_modnet_v0.1.12/
[s5]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_CrabNet/
[s6]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_modnet_v0.1.10/
[s7]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_Ax_CrabNet_v1.2.1/
[s8]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_Ax_10_90_CrabNet_v1.2.7/
[s9]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_AlchemBERT/
[s10]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_CrabNet_v1.2.1/
[s11]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_automatminer_expressv2020/
[s12]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_rf/
[s13]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_gptchem/
[s14]: https://matbench.materialsproject.org/Full%20Benchmark%20Data/matbench_v0.1_dummy/
[hurdle]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_XStack/xstack/experts2.py#L82-L99
[xfeatures]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_XStack/xstack/features4.py#L26-L85
[ximpute]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_XStack/xstack/experts4.py#L26-L35
[xexperts]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_XStack/xstack/experts2.py#L112-L176
[xpipeline]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_XStack/xstack/pipeline4.py
[xdisclosure]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_XStack/info.json
[rfcode]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_rf/run.py
[ammresults]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_automatminer_expressv2020/results.json.gz
[ammcode]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_automatminer_expressv2020/notebook.ipynb
[modnb]: https://github.com/modl-uclouvain/modnet-matbench/blob/7cc50f7e11c9e220277bce8190815e3294e5af2e/matbench_expt_gap/expt_gap_benchmark.ipynb
[modrunner]: https://github.com/modl-uclouvain/modnet-matbench/blob/7cc50f7e11c9e220277bce8190815e3294e5af2e/run_benchmark.py#L121-L155
[modarchive]: https://zenodo.org/records/6368562
[crabpaper]: https://www.nature.com/articles/s41524-021-00545-1
[crabcode]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_CrabNet/notebook.ipynb
[crab121]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_CrabNet_v1.2.1/notebook.ipynb
[saasspace]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_Ax_SAASBO_CrabNet_v1.2.7/utils/search.py
[saasinner]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_Ax_SAASBO_CrabNet_v1.2.7/utils/parameterization.py#L67-L109
[saasresults]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_Ax_SAASBO_CrabNet_v1.2.7/results.json.gz
[axresults]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_Ax_10_90_CrabNet_v1.2.7/results.json.gz
[darwinprep]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_darwin/preprocessing.py#L4-L36
[darwinrun]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_darwin/run.py#L34-L92
[alchemreadme]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_AlchemBERT/README.md
[alchemconfig]: https://github.com/materialsproject/matbench/blob/2d69448adcdad77c074ffb87619e17ac14366f39/benchmarks/matbench_v0.1_AlchemBERT/upstream/constants.py#L42
[gptcode]: https://github.com/kjappelbaum/gptchem-matbench/blob/87c8f6e24eacd4a1dcad6735eb903db330825cda/run_experiments_regression.py
