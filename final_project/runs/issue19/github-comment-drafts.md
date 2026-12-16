# 待使用者確認後再發布的 GitHub 留言草稿

## #19

P1 結果：TabPFN v3.5 官方五折，20/20 個外折，seed 5910，Kaggle T4。

| 任務 | C132 | S146 | S146 − C132（95% CI） |
|---|---:|---:|---|
| MP gap MAE (eV) | 0.2389 ± 0.0026 | 0.1973 ± 0.0019 | −0.0416 [−0.0460, −0.0381]，5/5 |
| MP metal AUC | 0.9691 ± 0.0004 | 0.9764 ± 0.0007 | +0.0074 [+0.0057, +0.0103]，5/5 |

- TabPFN 在每一折都優於同表示的 HGB：MP gap MAE 降低 0.25–0.28 eV，MP metal AUC 提高約 0.02。
- 加跑的 seed 5911 和 5912 結果一致：三 seed 平均為 MP gap S146 0.1983 ± 0.0015、MP metal S146 0.9763 ± 0.0003。
- 第一次 20 折使用強制 fp16，所有預測都是常數，該次結果無效。修訂（Amendment 01）後改用 autocast 重跑。
- 報告：`final_project/reports/11-mp-tabpfn.md`。
- 決策紀錄：`final_project/experiments/issue19/DECISIONS.md`。

## #18（四任務總表更新）

| 模型 | Expt gap MAE | Expt metal AUC | MP gap MAE | MP metal AUC |
|---|---:|---:|---:|---:|
| 傳統樹模型 | 0.4362 | 0.9726 | 0.4785 | 0.9548 |
| Transformer | 0.4500 | 0.9540 | 0.3599 | 0.9465 |
| CGCNN | — | — | 0.2622 | 0.9535 |
| TabPFN direct | 0.3521 | 0.97837 | **0.1983 ± 0.0015**（S146，三 seed） | **0.9763 ± 0.0003**（S146，三 seed） |

TabPFN 在 MP 的數值是三個 seed 的平均 ± seed SD，屬於探索性 benchmark。與 CGCNN 的比較同時改變了模型和表示，差異不能單獨歸因於其中一項。
