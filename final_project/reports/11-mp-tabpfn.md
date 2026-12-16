# TabPFN 3.5 在 MP 兩任務的官方五折：S146 讓能隙 MAE 降到 0.197 eV

Issue [#19](https://github.com/Lanli0226/matbench/issues/19) P1。對 `matbench_mp_gap` 和 `matbench_mp_is_metal`（各 106,113 筆結構），使用 Matbench 官方五折、模型 seed 5910，以 TabPFN v3.5 分別輸入 C132（Magpie 組成）與 S146（C132 加 6 項晶胞整體特徵與 8 項局部結構特徵），共 20 個外折。每折以完整的 outer train（84,890 或 84,891 筆）作為 context，未縮樣。

**定位。** 這是探索性 benchmark：官方折在本專案先前的實驗中已經用過，不算獨立盲測。主表是 seed 5910，± 是五折的樣本 SD（ddof=1）。另外加跑了 seed 5911 和 5912（Amendment 02），三 seed 的彙整見下一節，可以和神經網路的三 seed SD 直接比較。

## 三個模型 seed（5910／5911／5912）

每個 seed 都是 20 個外折，都通過獨立 `verify.py`。先取各 seed 的五折平均，再算三個 seed 的平均 ± seed 間樣本 SD（ddof=1），和神經網路結果的彙整方式相同。「seed 集成」是把三個 seed 的預測逐筆取平均後再評分。

| 任務 | 表示 | seed 5910 | seed 5911 | seed 5912 | 平均 ± seed SD | seed 集成 |
|---|---|---:|---:|---:|---:|---:|
| MP gap MAE (eV) | C132 | 0.2389 | 0.2376 | 0.2349 | 0.2371 ± 0.0020 | 0.2366 |
| MP gap MAE (eV) | S146 | 0.1973 | 0.2000 | 0.1976 | **0.1983 ± 0.0015** | 0.1976 |
| MP metal AUC | C132 | 0.9691 | 0.9691 | 0.9693 | 0.9692 ± 0.0001 | 0.9693 |
| MP metal AUC | S146 | 0.9764 | 0.9760 | 0.9764 | **0.9763 ± 0.0003** | 0.9764 |

- **S146 − C132**：MP gap ΔMAE 在三個 seed 分別是 −0.0416、−0.0377、−0.0373，平均 −0.0388 ± 0.0024；MP metal ΔAUC 分別是 +0.0074、+0.0068、+0.0071，平均 +0.0071 ± 0.0003。三個 seed 都是 S146 較佳。
- **seed 間差異很小**：seed SD 和五折 SD 差不多大，甚至更小。不同 seed 只改變 TabPFN 內部 ensemble 的前處理隨機性，模型權重本身不變，所以這個 SD 反映的是推論時的隨機性，和神經網路「重新訓練」造成的 seed SD 意義不同。
- **成本**：每個 seed 在 Kaggle T4×2 上約 2.6 小時，三個 seed 合計約 7.7 小時的 session 時間。


## 主要結果

| 任務 | 表示 | TabPFN 五折平均 ± fold SD | 同表示 HGB | TabPFN − HGB（逐折） |
|---|---|---:|---:|---:|
| MP gap MAE (eV) ↓ | C132 | 0.2389 ± 0.0026 | 0.4878 | −0.2489 ± 0.0015，5/5 |
| MP gap MAE (eV) ↓ | S146 | **0.1973 ± 0.0019** | 0.4785 | −0.2812 ± 0.0007，5/5 |
| MP metal AUC ↑ | C132 | 0.9691 ± 0.0004 | 0.9494 ± 0.0015 | +0.0197 ± 0.0013，5/5 |
| MP metal AUC ↑ | S146 | **0.9764 ± 0.0007** | 0.9548 ± 0.0011 | +0.0216 ± 0.0011，5/5 |

輔助指標：

- MP gap 的 RMSE：C132 0.4676，S146 0.4206 ± 0.0052 eV。
- MP metal 的 BA（以 0.5 為門檻）：C132 0.9077，S146 0.9225。
- MP metal 的 Brier score：C132 0.0653，S146 0.0558。

MAE 的計算方式是先把預測值以 0 為下限截斷再算誤差；原始預測也另外保存。

### 結構描述子消融（同模型，S146 − C132）

| 指標 | 平均差 | fold SD | 元素集合 cluster bootstrap 95% CI | 改善折數 |
|---|---:|---:|---|---:|
| MP gap ΔMAE (eV) | −0.0416 | 0.0011 | [−0.0460, −0.0381] | 5/5 |
| MP metal ΔAUC | +0.0074 | 0.0003 | [+0.0057, +0.0103] | 5/5 |
| MP metal ΔBA | +0.0148 | 0.0008 | [+0.0098, +0.0224] | 5/5 |

S146 只比 C132 多 14 欄，但 TabPFN 的 MP gap MAE 因此下降 17.4%。同樣這 14 欄，在 HGB 只讓 MAE 下降 1.9%（0.4878 → 0.4785）。Bootstrap 以元素集合為抽樣單位，每次抽樣的權重在 C132、S146 與五折之間共用（seed 20261211，4,000 次）。這個區間是在「模型已經擬合完成」的條件下計算的，沒有涵蓋重新訓練帶來的變異。

### MP gap 分層 MAE（五折平均）

| 能隙範圍 | C132 MAE | S146 MAE | C132 對總 MAE 的貢獻 | S146 對總 MAE 的貢獻 |
|---|---:|---:|---:|---:|
| 真零 | 0.1079 | 0.0918 | 0.0469 | 0.0399 |
| (0, 0.5] eV | 0.3293 | 0.2926 | 0.0325 | 0.0289 |
| (0.5, 3] eV | 0.3366 | 0.2744 | 0.1022 | 0.0833 |
| > 3 eV | 0.3517 | 0.2776 | 0.0572 | 0.0452 |

MP metal 在評分後依能隙範圍做了診斷，以下是非金屬被判成金屬的比例：

| 能隙範圍 | C132 | S146 |
|---|---:|---:|
| (0, 0.5] eV | 27.8% | 25.2% |
| (0.5, 3] eV | 2.2% | 1.7% |
| > 3 eV | 0.11% | 0.10% |

窄能隙非金屬仍是主要的錯誤來源。

### 合理性檢查：已見組成與未見組成（評分後診斷）

C132 的低 MAE 需要先排除洩漏或單純的組成檢索。檢查與結果如下：

- **折的建構**：五折的 test 兩兩不相交，合起來剛好覆蓋全部 106,113 筆，每折 train 與 test 的交集為 0。訓練程式只用 `X[train]`、`y[train]` 擬合。
- **依組成分層**：把每折的 test 依「相同 C132 向量是否出現在當折 train」分組，結果如下表。

| 表示 | 已見組成比例 | 已見 MAE | 未見 MAE |
|---|---:|---:|---:|
| TabPFN C132 | 32.5% | 0.2339 | 0.2413 |
| TabPFN S146 | 32.5% | 0.1717 | 0.2096 |
| kNN C132，k=1（fold 0） | 32.5% | 0.3161 | 0.4928 |
| kNN C132，k=5（fold 0） | 32.5% | 0.4025 | 0.4977 |

- **不是單純檢索**：TabPFN C132 在未見組成上的 MAE 與已見組成相近，而且遠低於 kNN。所以它的優勢不是靠查找同組成的多晶型。
- **同組成時靠結構分辨**：S146 在已見組成上改善最多（0.234 → 0.172）。同組成的多晶型能隙不同，這正是結構特徵能分辨的情況。
- **獨立證據**：pilot 的內驗證閘門只用 fold 0 的 outer train，以 40,000 筆 S146 為 context，得到 MAE 0.247 eV；比正式 S146 的 0.197 eV 略差，大致可由 context 只有約一半解釋。這個閘門完全沒有使用外測資料，可作為沒有外測洩漏的佐證。

## 結構特徵對照圖與同組成晶型排序（評分後分析）

![TabPFN C132／S146 與 HGB、Transformer、CGCNN 在 MP 的對照](figures/11-mp-tabpfn-structure.png)

**排序的定義與 Trent 第三輪分析相同**（[`10-neural-results.md`](10-neural-results.md#同組成不同晶型的能隙排序事前規格內)）：
- **配對方式**：在每個官方 mp_gap 測試折內，取 reduced formula 相同的材料兩兩配對，共 95,982 對。
- **排除真值平手**：真值能隙差 ≤ 1e-6 eV 的 11,207 對不計，剩 84,775 對有效配對。
- **判定**：預測的大小順序與真值相同才算對；預測值相同的平手算錯。

這些計數，以及真值差的中位數 0.2883 eV，都和 Trent 的 `polymorph-ranking.json` 逐項相同。TabPFN 使用未截斷的原始預測，三個 seed 各算一次。

| 模型 | 全部配對（84,775） | 真值差 > 0.5 eV（24,067） | 預測平手率 |
|---|---:|---:|---:|
| Transformer | 全部平手（0%） | 全部平手（0%） | 100% |
| CGCNN | 71.7% ± 0.6%（集成 73.4%） | 90.3% ± 0.1%（集成 91.8%） | 3.3% |
| TabPFN C132 | 0.03%（幾乎全部平手） | 0.03% | 99.93% |
| **TabPFN S146** | **79.8% ± 0.2%（集成 79.9%）** | **94.0% ± 0.1%（集成 94.1%）** | 0% |

（± 為三個 seed 的樣本 SD；集成是三個 seed 的預測取平均後再排序。）

- **C132 無法排序**：同組成的材料，C132 特徵完全相同，所以 TabPFN C132 和 Transformer 一樣，幾乎每對都給出相同預測。少數 0.07% 的配對預測不同，來自 GPU 推論的數值雜訊，不是模型真的分辨出晶型。
- **S146 排序優於 CGCNN**：S146 只多了 14 欄晶胞與局部結構描述子，排序正確率就從約 0% 升到 79.8%，比 CGCNN 高 8 個百分點；差距 > 0.5 eV 的配對達 94.0%。前面已見組成的 MAE 從 0.234 降到 0.172 eV，也是同一個現象。
- **對主張的影響**：在 TabPFN 上，「讀晶體結構才能分辨晶型」仍然成立，但結構資訊不一定要用圖網路取得，少量人工設計的距離與配位描述子就夠了。這只是描述性比較：模型和表示同時改變，而且 TabPFN 用的是預訓練權重。
- **證據**：[`runs/issue19/polymorph-ranking.json`](../runs/issue19/polymorph-ranking.json)。程式是 `experiments/issue19/polymorph.py`，圖由 `experiments/issue19/figure.py` 產生。

## 與其他模型的描述性比較（四任務總表）

| 模型 | Expt gap MAE (eV) ↓ | Expt metal AUC ↑ | MP gap MAE (eV) ↓ | MP metal AUC ↑ |
|---|---:|---:|---:|---:|
| 傳統樹模型 | 0.4362 | 0.9726 | 0.4785（HGB S146） | 0.9534（G138）／0.9548（HGB S146，本 issue） |
| Transformer（trent） | 0.4500 ± 0.0082 | 0.9540 ± 0.0022 | 0.3599 ± 0.0032 | 0.9465 ± 0.0007 |
| CGCNN（trent） | — | — | 0.2622 ± 0.0021 | 0.9535 ± 0.0006 |
| TabPFN direct | 0.3521 | 0.97837 | C132 0.2371 ± 0.0020；**S146 0.1983 ± 0.0015** | C132 0.9692 ± 0.0001；**S146 0.9763 ± 0.0003** |
| TabPFN Hurdle | 0.3087 | — | P2（未做） | — |

Transformer、CGCNN 和 TabPFN（MP）的 ± 都是三個 seed 的五折平均樣本 SD。TabPFN 的 seed 只影響推論時的隨機性，所以它的 SD 不代表重新訓練的變異。下列兩組比較同時改變了模型和表示，無法把差異單獨歸因於架構或原子距離：

- **TabPFN S146 vs CGCNN**：MAE 0.1973 對 0.2622，差 −0.065 eV；AUC 0.9764 對 0.9535。
- **TabPFN C132 vs composition Transformer**：MAE 0.2389 對 0.3599；AUC 0.9691 對 0.9465。

另有幾點限制：

- TabPFN 的權重來自 PriorLabs 預訓練，預訓練成本沒有算進本機成本。
- 各模型的訓練預算與硬體不同，因此不能說是等計算量的比較。
- Expt 與 MP 的標籤來源（實驗值或 DFT）、資料量和表示都不同，不能拿兩者的絕對 MAE 互相比較資料效率。

## 成本（Kaggle Tesla T4 ×2，每張 GPU 跑一個任務）

| 任務／表示 | 5 折 fit + predict 合計 | 單折 predict | peak allocated VRAM | 程序峰值 RAM |
|---|---:|---:|---:|---:|
| MP gap C132 | 75.8 min | 約 906 s | 8.85 GiB | 4.6 GiB（累計） |
| MP gap S146 | 77.1 min | 約 922 s | 8.86 GiB | 4.7 GiB（累計） |
| MP metal C132 | 73.7 min | 約 882 s | 7.48 GiB | 4.6 GiB（累計） |
| MP metal S146 | 75.2 min | 約 899 s | 7.49 GiB | 4.7 GiB（累計） |

- **fit 時間短**：TabPFN 的 fit 只做前處理（約 3–4 s），主要時間花在 predict 時對完整 context 做推論。
- **RAM 是累計值**：`ru_maxrss` 記錄的是整個 worker 程序的累計峰值，不是逐折的數值。
- **特徵生成**：138 欄基礎特徵加 8 項局部特徵，本機 CPU 約 757 s。
- **整體時間**：整個 Kaggle session 約 2.5 小時。

## Protocol 與修訂

1. **事前凍結。** 正式外折執行前，先在 commit `5f5515f5` 凍結以下內容：輸入雜湊、權重 SHA256（`ece4d67e…0be3`）、套件版本、runner 雜湊、seed、評分方式與 job 預算。依據是容量 pilot：只在 fold 0 的 outer train 內用合成標籤，量測 1k 到 84,890 的 context。
2. **第一次 20 折失敗。** 凍結設定使用 `inference_precision=torch.float16`，這是強制精度，會讓權重與歸約運算都以 fp16 進行。結果每一折都輸出常數：MP gap 全部是 6.3014，MP metal 全部是 0.5。pilot 當時只檢查預測值是否有限，所以沒有發現。失敗的收據與 verifier 報告保存在 [`runs/issue19/failed-fp16-v2/`](../runs/issue19/failed-fp16-v2/)。
3. **Amendment 01**（commit `8bcf25be`）：
   - 精度改為 TabPFN 在 GPU 上的預設 autocast（`"auto"`）；
   - 預測值是常數時直接報錯；
   - pilot 新增內驗證健全性閘門，只用 fold 0 outer train 的真實標籤：MP gap 內驗證 MAE 0.247 eV，常數平均預測為 1.354 eV；MP metal 內驗證 AUC 0.970。

   其他設定都沒有改：8 個 estimator、`fit_preprocessors`、seed、輸入與 folds 相同。這次修訂起因於明確的數值錯誤；看過的外測輸出只有那批常數預測，沒有任何能據以調參的資訊。
4. **正式結果**來自 Kaggle `matbench-issue19-train-all` Version 4。其他版本：Version 1 和 3 是 CLI 推送，因缺 secret 分別在 32 秒和 46 秒內失敗，沒有預測；Version 2 是上述 fp16 失敗執行。所以同一份 freeze 只有 Version 4 這一組外折預測。Version 4 20/20 個 job 完成，沒有失敗也沒有溢位警告。結果由獨立的 `verify.py` 重新計算：它不匯入訓練程式，會核對 freeze、輸入與預測的雜湊，以及每折的 ID、順序與真值，再計算各項指標與 bootstrap。

逐項決策與理由見 [`experiments/issue19/DECISIONS.md`](../experiments/issue19/DECISIONS.md)。

## 證據與重現

- **輸入**：manifest 是 [`runs/issue19/input-manifest.json`](../runs/issue19/input-manifest.json)，SHA256 `3c0f3715…7e04`。私有 Kaggle dataset 為 `lanli0226/matbench-issue19-mp-input`。原始 MP 資料的 SHA256 與 trent `36c0ab09` 相同。
- **凍結設定**：[`experiments/issue19/freeze.json`](../experiments/issue19/freeze.json)，SHA256 `27d7b30a…`。
- **容量 pilot**：[`runs/issue19/pilot-v7/`](../runs/issue19/pilot-v7/)。
- **逐筆預測與收據**：[`runs/issue19/official-v4/run/`](../runs/issue19/official-v4/run/)，含原始預測、target、ID、row、fold、設定、時間與顯存。
- **驗證報告**：[`runs/issue19/official-v4/verified-report.json`](../runs/issue19/official-v4/verified-report.json)。
- **seed 5911／5912**：結果在 [`runs/issue19/seed-5911/`](../runs/issue19/seed-5911/) 和 [`seed-5912/`](../runs/issue19/seed-5912/)，freeze 檔是 `experiments/issue19/freeze-s5911.json` 和 `freeze-s5912.json`；三 seed 彙整見 [`runs/issue19/seeds.md`](../runs/issue19/seeds.md)。彙整指令：`python final_project/experiments/issue19/seeds.py --seed 5910 REPORT RUN --seed 5911 REPORT RUN --seed 5912 REPORT RUN --out SEEDS.md`。
- **MP metal 的 HGB 基準**：[`runs/issue19/hgb-metal/`](../runs/issue19/hgb-metal/)。用 trent 的 `train_property.py` 固定規格補跑 C132／S146 各五折，共額外 10 折，與 TabPFN 的 20 折分開記帳。

```bash
python final_project/prepare_mp.py --data-dir RAW --output-dir MP_BASE --report BASE_JSON
python final_project/experiments/issue19/prepare.py --data RAW --base MP_BASE --preparation BASE_JSON --out INPUT
python final_project/experiments/issue19/baseline.py INPUT HGB_OUTPUT
python final_project/experiments/issue19/package_kernel.py PACKAGE --owner OWNER --dataset OWNER/DATASET \
  --freeze final_project/experiments/issue19/freeze.json --batch all
kaggle kernels push -p PACKAGE --accelerator NvidiaTeslaT4   # 之後在網頁附加 TABPFN_TOKEN secret 再 Save & Run All
python final_project/experiments/issue19/verify.py --dataset INPUT --freeze final_project/experiments/issue19/freeze.json \
  --run RUN_DIR --out VERIFIED
python final_project/experiments/issue19/report.py --report VERIFIED/report.json \
  --hgb final_project/runs/issue19/hgb-metal --round2 final_project/runs/round2-mp --out TABLES.md
```

- **權重存取**：需要 PriorLabs 授權的 token。Kaggle 透過 notebook Secrets（`TABPFN_TOKEN`）提供。repo、notebook 與輸出中都不含金鑰。
- **CLI 推送不帶 secret**：用 CLI 推送新版本時沒有帶上 secret，所以正式執行都改從 Kaggle 網頁進行。
- **Smoke 測試**：`verify.py` 和 `report.py` 曾用 20 個合成外折做過端到端測試。

## 限制

- **seed 的意義**：三個模型 seed（5910／5911／5912）都已完成，但 TabPFN 的 seed 只改變推論時的隨機性。分層、bootstrap 和逐折配對只用 seed 5910 計算。MP gap 的 Hurdle（TB）和 learning curve 屬於 P2／P3，尚未進行。
- **官方折曾使用過**：官方切分在本專案先前的實驗中已經用過，因此本結果是追加的探索性 benchmark。
- **精度與 Expt 不同**：TabPFN 在 Expt 任務用 fp32，MP 用 autocast。estimator 數也不同：Expt gap 從 4／8／16／32 中以內驗證選定，Expt metal（#3）固定為 8，MP 兩任務固定為 8。兩邊的 TabPFN 不是完全相同的設定。
- **消融範圍**：S146 的 14 欄一起加入，無法分出晶胞整體特徵與局部距離或配位特徵各自的貢獻；G138 這個中間消融沒有做。
- **窄能隙非金屬**：(0, 0.5] eV 的非金屬仍有 25% 被判成金屬。

## 後續工作（follow-up）

- **#18 四任務總表**：本報告的「與其他模型的描述性比較」已列出更新後的數值。#18 的 issue 本文由使用者維護，更新內容的留言草稿在 [`runs/issue19/github-comment-drafts.md`](../runs/issue19/github-comment-drafts.md)，等使用者確認後再發布。
- **期末投影片**：`final_project/slides/build_deck.js` 的四任務表那頁，需要把 MP 兩欄的 TabPFN 數值換成 S146 的 0.1973 和 0.9764，並註明三 seed 平均 ± SD（0.1983 ± 0.0015、0.9763 ± 0.0003）。投影片是隊友（trent）的產出，所以不由本 issue 直接修改，列為後續工作。
- P2／P3：MP gap 的 Hurdle 模型、learning curve。多 seed 已完成（Amendment 02）。

## AI 使用揭露

程式、Kaggle 調度、獨立驗證與本報告由 AI agent（Codex、Claude）依 issue 規格完成。每項決策和失敗都記錄在 `DECISIONS.md` 與交接紀錄，供人工審核。
