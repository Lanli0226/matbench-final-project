# 結構描述子對 能隙回歸 的影響

[MP 能隙](../README.md) · 1126 a6f001c2 · #19 · [TabPFN v3.5](../../../experiments/issue19/train.py)

## 資料與設計

106,113 筆 MP 結構，官方五折，種子 5910、5911、5912。

以完整訓練折作 context，8 個 estimator、自動混合精度。強制 fp16 產生常數的失敗執行另存。官方切分已使用過，屬探索性比較。

## 結果與限制

MAE 0.2371 ± 0.0020 → 0.1983 ± 0.0015 eV。

## 消融與對照

加入 6 項晶胞統計與 8 項近鄰特徵，ΔMAE −0.0388 ± 0.0024 eV。

## 硬體與計時

Kaggle 雙 T4，單任務一張。種子 5910 五折 fit + predict 的 C132、S146 分別為 75.8、77.1 分鐘。

## 重現

從 final_project 執行。[環境與輸入資料](../../../docs/reproduction.md) · [原始入口](../../../experiments/issue19/train.py) · [實驗設定與出處](../../catalog/issue19.json)


~~~bash
uv run --frozen python scripts/run_experiment.py --task matbench_mp_gap --experiment 07_tabpfn_structure -- --help
~~~

## 原始紀錄

- [experiments/issue19/README.md](../../../experiments/issue19/README.md)
- [experiments/issue19/DECISIONS.md](../../../experiments/issue19/DECISIONS.md)
- [reports/11-mp-tabpfn.md](../../../reports/11-mp-tabpfn.md)
- [runs/issue19/input-manifest.json](../../../runs/issue19/input-manifest.json)
- [runs/issue19/seeds.json](../../../runs/issue19/seeds.json)
- [runs/issue19/official-v4](../../../runs/issue19/official-v4)
- [runs/issue19/seed-5911](../../../runs/issue19/seed-5911)
- [runs/issue19/seed-5912](../../../runs/issue19/seed-5912)
- [runs/issue19/failed-fp16-v2](../../../runs/issue19/failed-fp16-v2)
- [runs/issue19/pilot-v5](../../../runs/issue19/pilot-v5)
- [runs/issue19/pilot-v7](../../../runs/issue19/pilot-v7)
