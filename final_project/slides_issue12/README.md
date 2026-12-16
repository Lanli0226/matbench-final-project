# Matbench 實驗能隙投影片（issue #10 ＋ #12）

Open Slide 來源為 `slides/issue12/index.tsx`（樣式、字型與講稿 notes 都在同一檔）。共 23 張：正文 19 張依課程講義順序（問題與主張 → 資料卡 → 基準 → 方法 → 論文重現 → #10 主表 → 排行榜 → #12 穩健性 → 消融 → 重現 → 限制 → 下一步 → 結論），備用 4 張（榜單配對表、切分／種子／超參數、失敗案例、AI 使用）。數字取自 `matbench_expt_gap/reports/issue10_results.md`、`issue12_results.md` 與 `runs/leaderboard-compare/leaderboard_compare.json`。

使用 Node.js 22.12 以上，在本目錄執行 `npm install` 後執行 `npm run dev`，從 Open Slide 首頁開啟「Matbench 實驗能隙：hurdle 模型（#10、#12）」。方向鍵換頁，F 進入簡報模式，講稿在 notes 抽屜與簡報者檢視。`npm run build` 產生靜態網站於 `dist/`。

英文版：`slides/issue12-en/index.tsx`（同樣 23 張與講稿，標題「Matbench experimental band gap: hurdle models (#10, #12)」），匯出為 `export/issue10_12_results_en.pptx`。

匯出：`export/issue12_results.pptx` 是 Open Slide viewer「Export as PPTX」產生的可編輯版（含講稿 notes），已用 PowerPoint 渲染檢查。「Export as image PPTX」的圖片版只留在本機，不進版控。
