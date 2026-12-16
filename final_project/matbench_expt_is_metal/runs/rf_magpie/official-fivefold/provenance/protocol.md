# RF/Magpie 重現事前規格

日期：2026-11-25；使用者選定 RF/Magpie CPU 基準。修改僅限 `analysis/matbench_expt_is_metal` 分支的本目錄，不更動原始資料、官方切分或既有分析。

## 目標與固定設計

- 重跑排行榜 RF-SCM/Magpie 在 `matbench_expt_is_metal` 的方法：只有化學式，故使用 132 欄 Magpie，不使用 Sine Coulomb Matrix。
- 原版 `RandomForestClassifier(n_estimators=500)`；本次明確固定 `criterion=gini`、`max_features=sqrt`、`bootstrap=True`，其餘沿用目前 sklearn 預設並完整保存。
- 官方 4,921 筆、五個原始 train/test folds。三個種子預先固定為 5910、5911、5912，每個種子完整五折，不挑最佳種子。每次使用 2 個 CPU jobs。
- 不調參、不選特徵、不縮放、不混入 expt_gap 的目標或其他任務標籤。固定方法沒有需要選擇的內驗證方案，完整使用每個官方訓練折。
- 主指標 balanced accuracy（BA），以金屬為正類，機率門檻嚴格 `p > 0.5`；另存 probability ROC AUC、F1、accuracy、混淆矩陣。
- 先核算官方保存的硬標籤作為比較基準；該歷史提交未保存機率，不能將其 BA 當 probability AUC。
- 不根據本次測試結果修改設定。先完成所有種子／fold，再整理結果與誤差。五折母體標準差（ddof=0）與跨種子標準差分開呈現。

## 歷史清理器與版本界線

查閱 Automatminer `v1.0.3.20191111`（commit `9f0cb61d59ac833e4c00e15d433139b48d6f45fd`）及榜單原始 `run.py`。原設定為 `DataCleaner(feature_na_method='mean', max_na_frac=0.01, na_method_fit='drop', na_method_transform='mean')`。它並非一律刪掉超過 1% 缺值的數值欄；`mean` 是另一條處理路徑。

本次以 `ElementProperty.from_preset('magpie', impute_nan=False)` 產生未做元素表填補的特徵，**必須確認全部 4,921 × 132 值皆有限**。若成立，這些純數值欄在上述清理器中無須缺值或類別處理，直接保留全部欄與列；若不成立，停止並報錯，不默默切換成先前專題使用的 `impute_nan=True`。

原榜單使用 sklearn 0.24.1、NumPy 1.20.1、Matbench 0.1.0、舊 Automatminer，且未固定 RF seed。本次是同方法在現代環境的重跑，不預先承諾逐位元一致，也不把成績接近當作恢復歷史環境。實際環境以 `pyproject.toml`、`uv.lock` 及執行紀錄保存。

Linux 主機的唯讀連線檢查逾時，本次使用本機 CPU，不修改 SSH 或服務。

## 完成驗證

1. 檢查原始資料與切分 SHA256、來源布林標籤、5 折互斥與完整覆蓋。
2. 以小型測試確認非法資料／非有限特徵會被拒絕、分類門檻及 estimator predict 一致。
3. 保存每折材料 ID、真值、金屬機率、硬標籤、官方歷史硬標籤、模型參數、fit 時間及檔案雜湊。
4. 獨立程式重讀官方原始標籤、切分與保存預測，重算各項指標、覆蓋率與種子統計。
5. 報告原榜單、此次重跑及差異；保留既有官方測試結果已被團隊看過的探索性評估限制。未獲指示前不 commit／push。
