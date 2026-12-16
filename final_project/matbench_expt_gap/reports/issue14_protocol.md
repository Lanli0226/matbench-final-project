# Issue #14｜TabPFN 在 Matbench 實驗能隙官方五折的事前規格

對應 [issue #14](https://github.com/Lanli0226/matbench/issues/14)，基底為 PR #13 的合併提交 `639cafa1`。比較 T（TabPFN 直接回歸）、TB（TabPFN hurdle）與 #10 的 B（HGB hurdle），並對公開榜單逐筆配對。官方測試折已在 #10 使用，本次只報參考名次。

## 固定輸入與環境

沿用 #10 的 4,604 筆資料、132 欄 Magpie 特徵與 `splits.json` 的 `official` 區塊。外折為 `KFold(5, shuffle=True, random_state=18012019)`；每個外訓練集沿用同一份檔案的內三折。沿用 #12 的固定模型種子 5910、T4、TabPFN 10.2.0、V3.5、FP32、`fit_preprocessors`、memory saving、停用 torch compile、單 preprocessing worker。

| 輸入 | SHA256 |
|---|---|
| 原始資料 | `783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2` |
| #10 切分（含官方內外折） | `7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6` |
| Magpie 特徵 | `13bb6d1b0c0256e3c1412f89d191d6660522dfd2df03680bbe785b5236216d66` |
| TabPFN `uv.lock` | `e0c4b4d6ab4985435d5b3d3f9dea21f5324fae5fdd4469ddcbed8ae4cd3afb3f` |
| TabPFN 分類／回歸共用權重 | `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3` |
| #10 逐筆預測（B 與 Dummy） | `a53b61f9cda1e07b3c5a8b7b48d1954d22728018ccc16b3f8db05b06e1ea9b61` |

## 選模、預算與開封

- 沿用 #12 ordered grid。T01–T04 為 4、8、16、32 estimators。T 的輸出下限為 0。TB 分類得到正能隙機率 p，回歸只用正能隙訓練列，得到截到非負的 r。p、r 共用同一列，依序比較 G1（p×r）、G2@0.5（p ≥ 0.5 時輸出 r，否則 0）。
- 每個外折各選 T、TB。以對應內三折的 MAE 算術平均選擇，差在 1e−12 eV 內依候選順序取先。內折 T 60、TB 120；外折 T 5、TB 10。每筆 fit 收據存列索引與預測雜湊。預計約兩小時 T4。中斷後只在同一執行識別下、從已驗證檢查點恢復缺件。195 次為正式 dispatch 預算，超額先停。
- 真實 fit 前本機提交本規格，核對切分、環境與權重。完成 180 筆內折後，在本機驗證列、收據與環境，封存每個外折的 T、TB 選擇、所有候選分數與內折證據雜湊。外折程式收到完整封存及外部傳入的 SHA256 才允許重擬。Colab 只輸出外測預測與收據，外測評分在本機用同一次封存預測進行一次。
- Colab 由使用者授權 Drive。每 5 分鐘、每階段完成與可控中斷時備份程式、收據、檢查點、日誌與結果，讀回核對 SHA256。使用 #12 的官方權重下載方式；憑證只存在執行環境記憶體。

## 指標、榜單與驗算

- 報每折 MAE、五折等權平均、五折樣本 SD（ddof=1）。T／TB 各使用單一固定種子，不估跨種子 SD。B 沿用 #10 的三個 seed，逐折預測逐一確認相同。
- 沿用 `leaderboard_compare.py` 的同折、同材料 ID 配對。依 #10 官方折的元素集合 bootstrap，用同一組抽樣權重套用所有五折，10,000 次有效抽樣，PCG64 seed 20261205，線性 2.5%／97.5% 分位。報 TB − T、TB − B 與逐個榜單條目的配對差。區間含 0 報平手。只有 TB − MODNet v0.1.12 的 95% 區間上界嚴格小於 0 才稱達到參考前四門檻。區間只涵蓋元素集合重抽。
- 獨立 verifier 根據收據與原始標籤重算內折選擇、核對外測 ID、從 p／r 重建 TB，並驗算五折指標及配對區間。確認後更新 #12 結果的榜單段落、中英投影片第 20 頁與交接紀錄。開發與驗證由 Codex 協助。
