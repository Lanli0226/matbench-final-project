# Matbench Open Slide 交付

Open Slide 維護兩份中文簡報。

| 簡報 | 編輯入口 | 可編輯 PPTX |
|---|---|---|
| 個別版（5 頁） | `slides/issue15/index.tsx` | [#15 TB 價電子消融](export/matbench_issue15_individual.pptx) |
| 全部版（43 頁） | `slides/all/index.tsx` | [Matbench PHYS 5910 完整簡報](export/matbench_all_experiments.pptx) |

全部版整合既有金屬性投影片（#3–5）、能隙投影片（#10、#12）、#14 官方五折以及 #15 消融。#15 的五頁由兩份簡報共用。

全部版採用 2026-12-09 官網快照，含實驗能隙榜 17 個公開方法及金屬性榜的兩個指標區。TB 的第 3／20 是將三個本組方法併入官網數值後的參考排序。#14 的配對區間沿用原封存。官網資料存於 `slides/all/official_leaderboards_20261209.json`。 [實驗能隙榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/) · [金屬性榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/)

使用 Node.js 22.12 以上。在此目錄執行 `npm install` 及 `npm run dev`，於 Open Slide 選擇簡報，再用下載選單的 **Export as PPTX** 匯出。
