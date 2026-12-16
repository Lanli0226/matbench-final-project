# MP 能隙

[回到總覽](../../README.md)

- [01_hgb_baseline · PBE 能隙的直方圖梯度提升樹基準](01_hgb_baseline/README.md)

  MAE 0.485420 ± 0.004388 eV（五折平均 ± 折間母體標準差），RMSE 0.750740 eV。

- [02_local_structure_ablation · 局部配位與近鄰距離的增量效果](02_local_structure_ablation/README.md)

  132、138、146 欄 MAE 依序為 0.487782、0.485420、0.478473 eV。146 欄的 RMSE 為 0.740952 eV。折間離散程度均用五折母體標準差。

- [03_transformer · 只用 MP 化學組成預測能隙](03_transformer/README.md)

  三種子五折平均 MAE 0.3599 ± 0.0032 eV，集成 0.3428 eV。只看組成無法區分同化學式的晶型。

- [04_cgcnn · 以晶體近鄰與距離預測 MP 能隙](04_cgcnn/README.md)

  三種子五折平均 MAE 0.2622 ± 0.0021 eV，集成 0.2405 eV。與組成 Transformer 同折同種子比較，15/15 組均較低。

- [05_cgcnn_distance_ablation · 移除原子間距離後的能隙誤差](05_cgcnn_distance_ablation/README.md)

  常數邊長 MAE 0.3478 ± 0.0055 eV，集成 0.3261 eV。只測過一種常數。

- [06_training_schedule · 延長訓練與餘弦學習率排程](06_training_schedule/README.md)

  延長訓練與餘弦重訓的 MAE 分別為 CGCNN 0.2422 ± 0.0023、0.2352 ± 0.0011 eV，Transformer 0.3393 ± 0.0020、0.3242 ± 0.0039 eV。

- [07_tabpfn_structure · 結構描述子對 能隙回歸 的影響](07_tabpfn_structure/README.md)

  MAE 0.2371 ± 0.0020 → 0.1983 ± 0.0015 eV。

- [08_polymorph_ranking · 辨識同一化學組成的不同晶型](08_polymorph_ranking/README.md)

  84,775 對中，CGCNN 正確率 71.7% ± 0.6%，集成 73.4%。能隙差 > 0.5 eV 的 24,067 對提高至 90.3% ± 0.1%。Transformer 全部預測平手。

- [09_neural_pilot · 小樣本試跑與中斷接續](09_neural_pilot/README.md)

  Transformer、CGCNN 末輪內驗證 MAE 各 0.7739、0.7996 eV。兩模型接續後權重都與連續訓練逐值一致。未用外測。

- [10_device_comparison · 跨機器、跨裝置重現測試](10_device_comparison/README.md)

  CGCNN 的第 2 折 RTX 5070 Ti 筆電版比 RTX 3090 平均高 0.015 eV，第 0 折 arm64 CPU 比 RTX 3090 高 0.016 eV。折數有限，不能推論固定裝置偏差。

- [11_tabpfn_polymorph · 同成分晶型的排序能力](11_tabpfn_polymorph/README.md)

  84,775 對有效比較，S146 排對 79.78%。此分析在評分後追加。
