# 神經網路逐筆測試預測

每個檔案對應一個實驗和一種模型，每列是一個測試材料。五折合併後，每個材料剛好出現一次，而且都由沒看過該材料的模型預測。`fold0-cpu-check` 和 `fold2-machine-check` 只有單一折，用於跨裝置與跨機器比對。

| 欄位 | 意義 |
|---|---|
| `material_id` | Matbench 官方材料 ID |
| `fold` | 該材料屬於哪一折的測試集（0–4） |
| `y_true` | 真值：能隙（eV），或是否為金屬（1 = 金屬） |
| `seed_5910`、`seed_5911`、`seed_5912` | 三個隨機種子各自的預測：能隙（eV），或金屬機率 |
| `ensemble` | 三個種子的平均 |

能隙預測未截斷，可能出現很小的負值。

| 檔名開頭 | 實驗 |
|---|---|
| `mp_gap`、`mp_is_metal`、`expt_gap`、`expt_is_metal` | 主結果 |
| `mp_gap-extended`、`mp_gap-cosine` | 延長訓練、cosine 重訓（看過測試集後加做） |
| `mp_gap-constant-distance` | 距離消融 |
| `expt_is_metal-nano-tabpfn` | nanoTabPFN 小型測試，見[報告 13](../../reports/13-nano-tabpfn.md)（看過測試集後加做） |

除 nanoTabPFN 外，由 [export_predictions.py](../../export_predictions.py) 產生。寫檔前會重算每折每種子的 MAE 或 ROC-AUC，並與 [neural-results](../neural-results/) 的分數核對，差異都小於 10⁻⁵。結果說明見[報告 10](../../reports/10-neural-results.md)。
