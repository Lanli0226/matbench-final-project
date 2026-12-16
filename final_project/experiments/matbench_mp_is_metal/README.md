# MP 金屬性

[回到總覽](../../README.md)

- [01_hgb_baseline · PBE 金屬性的直方圖梯度提升樹基準](01_hgb_baseline/README.md)

  ROC-AUC 0.953433 ± 0.001051（五折平均 ± 折間母體標準差），平衡準確率 0.8829，F1 0.8675。

- [02_transformer · 以 MP 化學組成判斷金屬性](02_transformer/README.md)

  三種子五折平均 ROC-AUC 0.9465 ± 0.0007，集成 0.9515。門檻 0.5 的平均平衡準確率 0.8775。

- [03_cgcnn · 以晶體圖判斷 MP 金屬性](03_cgcnn/README.md)

  三種子五折平均 ROC-AUC 0.9535 ± 0.0006，集成 0.9594。較 Transformer 平均高 0.0070，15/15 組配對均較高，與前輪樹模型 0.9534 接近。

- [04_threshold_tuning · 調整門檻能否減少窄能隙誤判](04_threshold_tuning/README.md)

  分類器調整後 CGCNN 平衡準確率 0.8939、Transformer 0.8785。換用能隙回歸門檻只達 0.8906、0.8710。

- [05_tabpfn_structure · 結構描述子對 金屬分類 的影響](05_tabpfn_structure/README.md)

  AUC 0.9692 ± 0.0001 → 0.9763 ± 0.0003。

- [06_narrow_gap_analysis · 比較窄能隙非金屬的誤判率](06_narrow_gap_analysis/README.md)

  MP 10,486 筆窄能隙樣本中，CGCNN、Transformer 平均誤判率各 32.5%、29.5%，前輪樹模型為 24.1%。實驗資料同段 272 筆中 Transformer 為 12.9%。

- [07_matched_recall · 固定金屬召回率後的窄能隙誤判](07_matched_recall/README.md)

  窄能隙誤判率為 HGB 24.09%、CGCNN 22.97%、Transformer 27.69%。

- [08_hgb_structure · 樹模型的結構特徵對照](08_hgb_structure/README.md)

  ROC AUC 0.94937 → 0.95483。
