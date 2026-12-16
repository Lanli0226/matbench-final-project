# 如何讀取統計結果

[結果總表](../results/leaderboard.csv)每列為一種設定。先看 task、id 和 metric，再核對實驗頁的切分與樣本範圍。每個官方折採相同權重。相同模型可能因比較設定出現多次。

| 欄位 | 解讀 |
|---|---|
| mean | 官方五折分數的平均。多種子再平均。 |
| sd_scope | fold_population 是五折母體標準差，seed_population 是跨種子母體標準差，seed_sample 或 seed 是跨種子樣本標準差。空白代表未列該統計。 |
| score | [逐折檔](../results/trent_folds.csv)依任務分別為 MAE（eV）或 ROC AUC。神經網路保留原始回歸值，MP TabPFN 依既有評分規則將負值截至零。 |

## 比較結果

- [MP 能隙](../experiments/matbench_mp_gap/07_tabpfn_structure/README.md)在同一 TabPFN 模型加入 14 個結構特徵，三種子的配對 MAE 差為 −0.0388 ± 0.0024 eV。
- [實驗能隙正則化](../reports/12-regularization.md)縮小了訓練與驗證差距，留一折檢查的驗證誤差仍增加 0.003 ± 0.003 eV。此處沒有測試成績。
- [相同金屬召回率](../experiments/matbench_mp_is_metal/07_matched_recall/README.md)使用測試標籤對齊門檻，只能診斷模型排序。請勿將該門檻當作部署設定。

## 耗時和失敗紀錄

[耗時表](../results/runtime.csv)保留來源的硬體與計時範圍。平行工作累計秒數不能當作牆鐘時間。N/A 表示缺乏獨立計時。原始事件、資源紀錄、試跑及失敗執行均可從 [run 索引](../results/run_files.csv)追溯。[Issue 19 的 fp16 失敗](../experiments/issue19/DECISIONS.md)不列入正式成績。

## 來源及限制

[1126 神經網路報告](../reports/10-neural-results.md)保留原本的遷移研究，另附 [trent 修訂版](../reports/10-neural-results-trent.md)。同一批資料反覆用於探索，模型和表示一起改變時無法分離因果貢獻。論文出處和 AI 使用說明見各原始報告。Codex 協助整理分支、建立索引、環境配置與驗算程式，沒有新增訓練成績。
