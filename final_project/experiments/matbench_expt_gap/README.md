# 實驗能隙

[回到總覽](../../README.md)

- [01_hgb_baseline · 實驗能隙的直方圖梯度提升樹基準](01_hgb_baseline/README.md)

  MAE 0.436169 ± 0.023854 eV（五折平均 ± 折間母體標準差），RMSE 0.8157 eV。692 筆負預測依規格保留。

- [02_wide_gap_screening · 固定名額下的寬能隙選材與元素集合外推](02_wide_gap_screening/README.md)

  首輪官方 A/B 命中 299/323 筆。第二輪內驗證選模後，官方為 293/326，元素集合互斥為 313/326。B 每折多命中 6.6 ± 2.5 與 2.6 ± 2.1 筆（折間樣本標準差）。三種子排名相同。

- [03_zhuo_reproduction · 重現 Zhuo 兩階段模型並移植到官方五折](03_zhuo_reproduction/README.md)

  作者切分分類準確率 0.8963，低於論文 0.92，獨立 SVR 的 RMSE 為 0.4409 eV。官方五折端到端 MAE 0.396894 ± 0.018490 eV（折間母體標準差），RMSE 1.0029 eV，寬能隙命中 301/464。兩套評分母體不同。

- [04_hurdle_regression · 直接回歸與兩階段能隙預測（#10）](04_hurdle_regression/README.md)

  元素集合互斥時 A、B 的 MAE 為 0.441、0.364 eV，配對差 −0.077 eV（95% CI −0.093 至 −0.060）。官方五折為 0.4283、0.3566 eV。HGB 三個種子的預測相同，分折仍有變異。

- [05_tabpfn_robustness · 更換元素集合切分後，兩階段模型是否仍有優勢？（#12）](05_tabpfn_robustness/README.md)

  分組 MAE（平均 ± 切分 SD，eV）為 A 0.440 ± 0.001、B 0.370 ± 0.006、B′ 0.361 ± 0.007、T 0.371 ± 0.001、TB 0.319 ± 0.003。B 與 T 平手。TB − T 為 −0.0514 eV（95% CI −0.0626 至 −0.0408）。僅評估切分穩健性，不能與官方榜單排名。

- [06_tabpfn_official · TabPFN 在官方五折的直接與兩階段回歸（#14）](06_tabpfn_official/README.md)

  官方 MAE（平均 ± 折 SD）為 T 0.3521 ± 0.0266、TB 0.3087 ± 0.0302 eV。只是單一模型種子。TB 在 17 項中列第 3，因 #10 已用過同一官方切分，僅供參考。

- [07_valence_ablation · 分別移除分類與回歸分支的價電子特徵（#15）](07_valence_ablation/README.md)

  完整模型、移除 p 分支 C 組、移除 r 分支 C 組的端到端 MAE 依序為 0.3193、0.3214、0.3184 eV。相對完整模型的兩組差值區間都含零。

- [08_transformer · 用實驗化學式預測能隙](08_transformer/README.md)

  三種子五折平均 MAE 0.4500 ± 0.0082 eV，集成 0.4263 eV。每折選前 10%，共 464 名，命中能隙 > 3 eV 者 265 ± 5.6 筆，低於前輪機率排序的 323 筆。

- [09_regularization · 正則化能改善內驗證誤差嗎？](09_regularization/README.md)

  原設定驗證 MAE 0.438 ± 0.003 eV，留一折挑參數後多 0.003 ± 0.003 eV。未見改善。

- [10_fit_diagnosis · 訓練與內驗證差距](10_fit_diagnosis/README.md)

  實驗能隙從頭訓練的 MAE 為 0.276 eV，驗證 MAE 為 0.438 eV。

- [12_oof_diagnostics · 舊預測的誤差分解與特徵準備（#10 前置分析）](12_oof_diagnostics/README.md)

  按材料等權合併，HGB 與 Zhuo 的零能隙 MAE 分別為 0.3331、0.2387 eV，正值 MAE 為 0.5535、0.5768 eV。官方五折有 1,252 筆測試材料的元素集合也在同折訓練資料中。
