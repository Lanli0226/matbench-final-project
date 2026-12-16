# 合成表格預訓練的小型測試

[實驗金屬性](../README.md) · trent 5437bad2 · [nanoTabPFN](../../../nano_tabpfn_expt_metal.py)

## 資料與設計

官方五折，132 欄 Magpie。種子 5910、5911、5912。

上游 6071eec，三層約 36 萬參數。每個種子預訓練 2,500 步，以內驗證在五種表示間選擇。

## 結果與限制

五折都選每五欄一組。測試 AUC 0.9162 ± 0.0024，落後完整輸入 RF 0.9725。已看過外測後追加。

## 消融與對照

未預訓練 AUC 0.5253，同分組邏輯迴歸 0.8920，完整 132 欄邏輯迴歸 0.9341。

## 硬體與計時

RTX 5070 Ti Laptop GPU，預訓練約 7 分鐘，評估約 1.5 分鐘。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../nano_tabpfn_expt_metal.py) · [實驗設定與出處](../../catalog/trent.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_expt_is_metal --experiment 11_nano_tabpfn -- --help
~~~

## 原始紀錄

- [reports/13-nano-tabpfn.md](../../../reports/13-nano-tabpfn.md)
- [runs/neural-results/nano-tabpfn-expt_is_metal.json](../../../runs/neural-results/nano-tabpfn-expt_is_metal.json)
- [runs/neural-predictions/expt_is_metal-nano-tabpfn.csv.gz](../../../runs/neural-predictions/expt_is_metal-nano-tabpfn.csv.gz)
