# 實驗金屬性

[回到總覽](../../README.md)

- [01_hgb_baseline · 實驗金屬性的直方圖梯度提升樹基準](01_hgb_baseline/README.md)

  ROC-AUC 0.972633 ± 0.001819（五折平均 ± 折間母體標準差），平衡準確率 0.9138，F1 0.9127。

- [02_rf_magpie · 重現 RF/Magpie 金屬分類基準](02_rf_magpie/README.md)

  平衡準確率（BA）0.914490 ± 0.000628，機率 AUC 0.972574 ± 0.000113，均為三種子平均 ± 母體 SD。原榜單僅有硬標籤，BA 0.916659，無法比較機率 AUC。

- [03_rf_monotonic_ablation · 限制金屬機率隨電負度差單調下降](03_rf_monotonic_ablation/README.md)

  單調 RF 的 BA 0.913475 ± 0.000509，AUC 0.972532 ± 0.000060，誤差為跨種子母體 SD。

- [04_e_means · 加入 e-means 群中心距離](04_e_means/README.md)

  加入距離後 BA 0.911710 ± 0.000690，AUC 0.970796 ± 0.000126，誤差為跨種子母體 SD。

- [05_rf_optimization · 五階段獨立檢驗 RF 設定](05_rf_optimization/README.md)

  五階段 BA 依序為 0.916162 ± 0.000188、0.908058 ± 0.000189、0.914701 ± 0.000585、0.914081 ± 0.000834、0.908854 ± 0.001782，誤差為跨種子母體 SD。

- [06_classifier_comparison · 固定 Magpie 特徵比較四種分類器](06_classifier_comparison/README.md)

  TabPFN 的 BA 0.924180 ± 0.000402，AUC 0.978369 ± 0.000334。TabICL 的 BA 0.921544 ± 0.001738。誤差為跨種子樣本 SD，計算預算不同。

- [07_physical_ablation · 移除五組物理描述子（#4）](07_physical_ablation/README.md)

  移除未填滿軌域後，四種模型與切分組合的 BA、AUC、Brier 均變差。其餘各組 BA 變化在 ±0.3 個百分點內，方向不一致。

- [08_grouped_classifier · 元素集合互斥切分與調參比較（#3）](08_grouped_classifier/README.md)

  分組 TabPFN 的 BA 0.920201 ± 0.000656、AUC 0.973787 ± 0.000425，誤差為跨種子樣本 SD。分組 BA 比 TabICL 高 0.231 個百分點，低於折間 SD 0.335 個百分點。

- [09_paired_error_analysis · 配對比較錯分材料（#5）](09_paired_error_analysis/README.md)

  TabPFN 相對 RF 每折淨修正官方 9.5 筆、分組 12.0 筆。BA 配對差分別為 +0.97 ± 0.05、+1.22 ± 0.06 個百分點，誤差為跨種子樣本 SD。沿用舊預測，無獨立重訓。

- [10_transformer · 用實驗化學式判斷金屬性](10_transformer/README.md)

  三種子五折平均 ROC-AUC 0.9540 ± 0.0022，低於前輪樹模型的 0.9726。集成 AUC 0.9624，門檻 0.5 的集成平衡準確率 0.8972。

- [11_nano_tabpfn · 合成表格預訓練的小型測試](11_nano_tabpfn/README.md)

  五折都選每五欄一組。測試 AUC 0.9162 ± 0.0024，落後完整輸入 RF 0.9725。已看過外測後追加。
