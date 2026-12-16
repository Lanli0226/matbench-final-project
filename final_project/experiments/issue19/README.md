# Issue #19｜MP 兩任務的 TabPFN 官方五折

基底與描述子來源為 `trent` 的 `36c0ab09e1c8f5776b8a32712a9c2513fc4c7371`。P1 為 MP gap 直接回歸及 MP is metal 機率分類，各使用 C132、S146 和官方五折，模型 seed 5910。P2/P3 為選做延伸。

## P1 執行順序

1. 使用 `final_project/prepare_mp.py` 對已核對的兩份官方原始資料建立 138 欄基礎檔。再執行本目錄的 `prepare.py`，沿用 `round2_mp.py` 的八個局部近鄰統計，保存 146 欄及官方兩套折索引。兩任務以原始資料逐列相同的完整結構共享描述子，標籤分開保存。
2. Kaggle 用 `NvidiaTeslaT4`，每張 GPU 分配一個任務的獨立程序。只在 pilot 使用合成標籤，先測 1k、5k、10k、20k、40k，再測完整 84,890 context 及 21,223 query。Pilot 的容量測試不計算實驗外測成績。記錄實際兩張 GPU、CUDA、各 GPU 峰值記憶體、程序峰值 RAM、fit/predict wall time 和失敗。
3. 從正式容量 pilot 的證據封存設定，再提交 protocol、輸入雜湊、權重、環境和編排預算。優先使用完整 context。最終凍結為 8 個 estimator、TabPFN GPU autocast（`"auto"`）、`fit_preprocessors`、memory saving（Amendment 01：強制 fp16 曾使預測退化為常數，見 `DECISIONS.md`）；模型權重與套件是 #12 的 TabPFN 3.5／10.2.0。若需縮樣，另行固定修訂規格與選樣 seed，結果標示為 subsampled。
4. 依凍結程式執行 C132、S146 共 20 項工作。每折保留原始預測、目標、原始 ID、樣本順序、資料／模型雜湊、預算及時間。全部結果齊備後才交給獨立 `verify.py` 評分。
5. MP gap 的 C132／S146 HGB 源自 `final_project/runs/round2-mp/`。已核對既有 MP metal HGB AUC 0.9534 是 G138，因此使用原 `train_property.py` 固定規格補 C132/S146 共十折。Transformer 與 CGCNN 只做跨表示／跨模型描述性比較。

## 入口

```bash
python final_project/prepare_mp.py --data-dir RAW --output-dir MP_BASE --report BASE_JSON
python final_project/experiments/issue19/prepare.py --data RAW --base MP_BASE --preparation BASE_JSON --out INPUT
python final_project/experiments/issue19/baseline.py INPUT HGB_OUTPUT
python final_project/experiments/issue19/package_kernel.py PACKAGE --owner ACCOUNT --dataset OWNER/DATASET --freeze final_project/experiments/issue19/freeze.json --batch all
kaggle kernels push -p PACKAGE --accelerator NvidiaTeslaT4
python final_project/experiments/issue19/verify.py --dataset INPUT --freeze FREEZE_JSON --run RUN_DIR --out VERIFIED
```

Kaggle 私有 notebook 使用 Secrets 讀取 `TABPFN_TOKEN`。本機 `.env` 和金鑰均不放入任何 notebook、資料包、輸出或 log。正式 freeze 為本目錄 `freeze.json`（commit `8bcf25be`），結果見 [`reports/11-mp-tabpfn.md`](../../reports/11-mp-tabpfn.md)。兩組官方切分曾用於歷史實驗，P1 為追加探索性 benchmark。AI 協助依 issue 規格撰寫程式、調動運算及獨立驗證。
