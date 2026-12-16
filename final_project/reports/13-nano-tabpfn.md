# nanoTabPFN 小型測試：expt_is_metal

**結果：測試 AUC 0.916 ± 0.002，落後邏輯迴歸（0.934）與隨機森林（0.972）。** 預訓練有效（未預訓練只有 0.525），但這個規模不足以實用。這是看過測試集後才加做的探索性測試，目的是了解 TabPFN 的原理。

## 做法

1. **預訓練**：使用 [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN)（commit `6071eec`）原本的模型與訓練程式，沒有修改。3 層、約 36 萬參數、2,500 步、每步 32 張合成表格。每張表 150 列、最多 5 個特徵、兩類。三個種子各訓練一次，沒有用到材料資料。
2. **預測**：把訓練折的材料與答案當作上下文，直接預測測試折，權重不更新。
3. **輸入方式**：模型只學過 5 個特徵，我們有 132 個 Magpie 特徵，所以比較五種輸入方式。各折用與 Transformer 相同的內驗證切分選擇，選定後才評分測試折，且只評分選中的方式。

| 輸入方式 | 內驗證 AUC（五折、三種子平均） |
|---|---:|
| 每 5 個特徵一組，各組機率取平均 | **0.909** |
| 132 個全部放入 | 0.905 |
| PCA 壓成 5 個 | 0.881 |
| ANOVA F 值最高的 20 個 | 0.862 |
| ANOVA F 值最高的 5 個 | 0.848 |

五折都選到「每 5 個一組」。

## 官方五折測試結果

| 模型 | AUC | Balanced accuracy |
|---|---:|---:|
| 隨機森林（500 棵、132 個特徵、單一種子） | 0.972 | 0.915 |
| 邏輯迴歸（132 個特徵） | 0.934 | 0.863 |
| **nanoTabPFN（3 種子平均 ± 種子 SD）** | **0.916 ± 0.002** | **0.817 ± 0.005** |
| 邏輯迴歸（同樣每 5 個一組） | 0.892 | 0.806 |
| nanoTabPFN，未預訓練 | 0.525 | 0.500 |

- 相同輸入下，nanoTabPFN 在五折都勝過邏輯迴歸。
- 預訓練表格遠小於我們的資料（約 3,900 筆、132 個特徵），這可能是主要瓶頸，尚未驗證。

## 重現

在 `final_project/` 執行。需要 NVIDIA GPU，並安裝 `torch`、`h5py`、`scikit-learn`、`schedulefree` 和 `matminer==0.10.1`。內驗證切分由 [prepare_neural_tasks.py](../prepare_neural_tasks.py) 產生。在 RTX 5070 Ti 筆電上，預訓練約 7 分鐘，評估約 1.5 分鐘。

```bash
git clone https://github.com/automl/nanoTabPFN.git work/nanotabpfn/upstream
git -C work/nanotabpfn/upstream checkout 6071eec
curl -L -o work/nanotabpfn/300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628"
python prepare_expt_metal.py work/data/matbench_expt_is_metal.json.gz --output work/nanotabpfn/features.npz --manifest work/nanotabpfn/features.json
python nano_tabpfn_expt_metal.py pretrain work/nanotabpfn
python nano_tabpfn_expt_metal.py evaluate work/nanotabpfn work/nanotabpfn/results.json work/nanotabpfn/predictions.csv
```

- 程式：[nano_tabpfn_expt_metal.py](../nano_tabpfn_expt_metal.py)
- 各折分數：[nano-tabpfn-expt_is_metal.json](../runs/neural-results/nano-tabpfn-expt_is_metal.json)
- 逐筆預測：[expt_is_metal-nano-tabpfn.csv.gz](../runs/neural-predictions/expt_is_metal-nano-tabpfn.csv.gz)

程式、執行與報告由 Claude 協助完成。
