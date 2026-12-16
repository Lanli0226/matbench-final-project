# 原有資料與特徵的固定分類器比較：事前規格

日期：2026-11-26。基底：`f0ef6f6919f4650d8ae52bf0e52e5c791559b384`。
執行分支：`experiment/expt-metal-classifiers-colab-20261126`，不推送 trent。

## 問題與唯一變因

只替換分類器，檢查同一組 Magpie 描述符能否改善實驗金屬分類。保留原始 4,921 筆 composition／is_metal、132 欄特徵與官方五折。無新增材料資料、元素性質表、嵌入、物理特徵、分群、調參、校準或模型間集成。預訓練權重是經使用者允許的模型資產；預訓練計算成本與從零擬合不同，不能宣稱等總計算預算。

原始資料：Matbench `matbench_expt_is_metal`，原始 metadata／授權維持上游紀錄。一筆為化學組成的實驗金屬性標籤，並非唯一晶體結構。金屬 2,451、非金屬 2,470。composition-only 無法區分同組成不同晶相；官方隨機切分也不代表元素組合外推。

| 固定模型 | 參數 |
|---|---|
| RF | sklearn 1.9.1；500 trees、gini、bootstrap、max_features=11（132 欄 sqrt）、leaf=1、2 CPU threads |
| CatBoost | 1.2.10；1500 iterations、depth=6、learning_rate=.03、l2_leaf_reg=5、CPU threads=2；不使用外測早停 |
| TabICL v2 | 套件 2.2.0；8 estimators、batch_size=1、FP32、CUDA、use_amp=False、use_fa3=False、kv_cache=False、offload_mode=auto |
| TabPFN 3.5 | 套件 10.2.0；8 estimators、auto_scale_n_estimators=False、CUDA FP32、fit_preprocessors、memory_saving_mode=True、compile=False、preprocessing jobs=1 |

TFM 的多個估計器屬作者模型內部固定流程；不與其他分類器做集成。其預處理只在每折訓練資料 fit，再 transform 測試資料；不額外啟用測試集合統計。TabICL 預訓練欄數 2–100，本次仍保留 132 欄，列為限制。

## 可追溯輸入與權重

- 原始 gzip SHA256：`8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887`。
- 官方切分 SHA256：`94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d`。
- 既有 features.npz SHA256：`0448471da2a9b78b591ae96c36126689cd0974e71ca457f6d75b31d65fb0d35d`。
- TabICL：`jingang/TabICL` revision `d700cf089377a49ad3cf4d74e3e151c84dfe28b8`；檔案 `tabicl-classifier-v2-20260212.ckpt`，SHA256 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`。
- TabPFN：固定 `tabpfn-v3.5-20260909.safetensors`；首次取得後、任何 fit 前固定 SHA256，後續逐折比對。須由人完成 PriorLabs 帳號／授權；token 不列印、不提交。初始規格使用 Colab Secret；本次依後續使用者指示，從本機 `.env` 僅取單一 key，以暫存檔載入 runtime 記憶體後刪檔。無授權則記 blocked，不能換舊版本。
- 執行後供未來重跑鎖定的 TabPFN SHA256：`ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`。此 hash 是本次取得後確認，並非事前已知；初始規格快照保存在各 run 的 provenance。
- 作者說明 TFM 使用合成預訓練資料；本專題未獨立稽核其完整預訓練內容。

## 執行與停止規則

只用 ego-browser 操作 Colab 網頁，從 GitHub 開新 notebook。只建立本實驗專用 T4 runtime；現有額度，最多 4 小時，不升級、不購買。首次 cell 記起始與 deadline，安裝時間計入。最低可用 RAM 8 GiB、T4 可用 VRAM 12 GiB。固定三 seeds：5910、5911、5912；每 seed 官方五折，嚴格 `probability > 0.5`。

私人 repo 的網頁 OAuth 不提供 runtime shell Git 憑證。本 notebook 以瀏覽器上傳最小來源包：只含本實驗程式／規格／鎖檔、既有特徵、官方切分與同一份原始 gzip，逐檔比對事前 SHA256。來源包記錄實際 Git commit，但不是 runtime 內重新建立的 Git commit；不傳送 `.git`、PAT、SSH 金鑰或其他工作成果。

先對每模型做完整 outer-fold-0 訓練 context 的資源 smoke test，只預測訓練列、不存 smoke 分數。通過後才做其 15 個正式折。依序 RF、CatBoost、TabICL、TabPFN；模型上限分別 15、30、60、60 分鐘（含 smoke），單 worker 最多 10 分鐘。全程 deadline 前 15 分鐘停止排新工作。失敗停止該模型，不改樣本、特徵、精度或估計器數補跑。只終止本程式建立的 worker；不碰其他 runtime。

每完成折即建立可下載快照，最後下載完整 bundle 與 executed notebook。每次保存 fit／predict 時間、1 秒抽樣子行程 RSS 峰值及 TFM torch allocated VRAM 峰值；VRAM 非 nvidia-smi 總佔用、RSS 抽樣也可能漏掉瞬間峰值。資源 smoke test 是實際 T4 可行性的判準。

## 驗算與主張限制

逐筆保存 id／target／positive-class probability。獨立程式核對官方 test ID 順序、原始 label、機率區間、預測 hash，重算 BA、probability AUC、accuracy、F1、AP、MCC、Brier 與 confusion matrix。

各 seed 先取五折等權平均，再報三 seed 平均與樣本 SD；五折 SD 另列。相對 RF 的差值使用配對 seed，附 SD。只有完整 15 折模型列總分；受阻／逾時的部分結果不能代表完整成績。既有 Windows RF BA=0.9144901958573612、AUC=0.9725738763887852 作歷史參考；Colab RF 重跑作本次對照，不要求跨硬體位元完全一致。

官方測試折已在先前工作被查看；此次固定規格後不再依測試分數選設定，屬探索性比較，不是未看過的新測試集。三 seeds 不能支持強顯著性主張；差異落在變異範圍內報平手。與榜單數字比較時區分 hard-label AUC、probability AUC、BA，不能混用。未執行或未驗算的模型不得寫為完成。

## 原始來源

- [Matbench](https://github.com/materialsproject/matbench)：官方資料與切分；本專案保存 hash。
- [CatBoost 參數](https://catboost.ai/docs/en/references/training-parameters/)：固定 CPU 分類器。
- [TabPFN 固定版官方原始碼](https://github.com/PriorLabs/TabPFN/tree/3b6867eb8e6b3410b10969182e5b1b8811eb73c9)：版本 factory、FP32 與 checkpoint 介面。
- [TabPFN 3.5 技術報告](https://arxiv.org/abs/2609.17895v3)。
- [TabICL 固定版官方原始碼](https://github.com/soda-inria/tabicl/tree/0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3)。
- [TabICLv2](https://arxiv.org/abs/2602.11139v2)。

本實驗只比較固定分類器，沒有重現上述論文全部資料或完整預算。OpenAI Codex 協助程式、文獻核對、操作與報告；所有實際成績以逐折預測及獨立驗算為準。
