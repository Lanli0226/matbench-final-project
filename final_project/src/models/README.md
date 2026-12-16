# 模型與執行入口

共用程式保留原有匯入與資料路徑。實驗設定集中於 [catalog](../../experiments/catalog)，所有模型透過 [run_experiment.py](../../scripts/run_experiment.py) 選擇。

| 類別 | 程式 | 輸入與用途 |
|---|---|---|
| HGB | [四任務](../../train_property.py) · [選材](../../train_screening.py) · [結構](../../round2_mp.py) | 組成、晶胞與近鄰統計 |
| RF、Extra Trees | [RF/Magpie](../../matbench_expt_is_metal/src/rf_magpie/) | 官方重現、單調限制、分群、五階段優化 |
| RF、CatBoost、TabICL、TabPFN | [四分類器](../../matbench_expt_is_metal/src/classifier_comparison/run.py) · [分組](../../matbench_expt_is_metal/src/grouped_classifier/train.py) | 固定特徵與分組切分 |
| Hurdle | [兩階段](../../matbench_expt_gap/src/experiment.py) · [穩健性](../../matbench_expt_gap/src/robustness.py) | 直接回歸與先判零再回歸 |
| SVC、SVR | [Zhuo](../../round2_zhuo.py) | 文獻重現與官方五折 |
| Transformer、CGCNN | [模型與訓練](../../train_neural_pilot.py) · [折訓練](../../train_task_fold.py) · [正則化](../../regularize_expt_gap.py) | 元素分率、晶體鄰居與距離 |
| TabPFN | [實驗能隙](../../matbench_expt_gap/src/official_tabpfn.py) · [MP 雙任務](../../experiments/issue19/train.py) | 完整 context 下的回歸和機率分類 |
| nanoTabPFN | [合成預訓練與推論](../../nano_tabpfn_expt_metal.py) | 5 欄合成表格和 132 欄 Magpie |

[化學式特徵](../../prepare_features.py) · [MP 特徵](../../prepare_mp.py) · [神經網路資料](../../prepare_neural_tasks.py) · [價電子消融](../../matbench_expt_gap/src/valence_ablation.py) · [物理消融](../../matbench_expt_is_metal/src/physical_ablation/train.py)
