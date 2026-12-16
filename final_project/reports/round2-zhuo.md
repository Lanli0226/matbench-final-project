# Zhuo 兩階段模型的數值重現與官方五折移植

Zhuo、Mansouri Tehrani 和 Brgoch（2018）由化學式建立 136 個特徵，以 SVC 分類金屬／非金屬，再用只看正能隙的 SVR 預測能隙。論文補充資料表 S2 指定 RBF 分類 accuracy 0.92、回歸 RMSE 0.45 eV 和 R² 0.90。[原論文與補充資料](https://doi.org/10.1021/acs.jpclett.8b00124)

**作者公開設定。** 從作者 2022 年版本取出兩份工作表、元素表與程式。照該版本以種子 15 對各表各自抽取 10% 測試列，於訓練集 fit StandardScaler。兩模型 gamma 均為 0.01；SVC 的 C 為 10^1.5，SVR 的 C 為 10、epsilon 為 0.1。分類 4,424 筆訓練、492 筆測試，準確率 **0.8963**（較論文低約 2.4 個百分點）。回歸 3,506 筆訓練、390 筆測試，RMSE **0.4409 eV**、R² **0.9013**。回歸接近論文，分類沒有重現至論文顯示精度。作者後續釋出的切分是否與論文完全一致未獲確認，差距成因仍未知。按原始字串計算，分類測試 2/492 筆、回歸測試 192/390 筆的化學式也出現在對應訓練集。[固定版本原始碼與資料](https://github.com/yzhuo33/BandGapPredictor/tree/903b373ee5b188a3a9253caa158c4e4253d892a5)

**移植到同一測試集。** 以作者元素表對全部 4,604 個化學式計算組成加權平均、範圍、最大和最小四組描述子。每個官方外折重新訓練，不使用原作者模型權重或原工作表標籤。Sb2XeF14 在作者元素表有缺值，改由該次模型的訓練列中位數填補。使用作者公布的固定參數，依作者程式將整條流程輸出四捨五入至 0.01 eV。這是文獻固定參數參考組，與 A/B 內驗證選模的運算預算不同。

| 指標 | 官方五折結果 |
|---|---:|
| 金屬／非金屬準確率（平均） | 0.8966 |
| 全體 MAE / RMSE（平均，eV） | 0.3969 / 1.0029 |
| 真實正能隙組的端到端 MAE（平均，eV） | 0.5764 |
| 寬能隙命中（五折） | 50、67、61、64、59，合計 301 / 464 名額 |

文獻的 0.45 eV 是正能隙工作表上單獨 SVR 的 RMSE。官方 1.0029 eV 同時衡量第一階段誤判及回歸誤差，涵蓋零能隙材料。與同一官方五折的固定 A/B 比較才可直接解讀名單成效，分別為 299、323 個命中，內驗證 A/B 為 293、326 個。[逐折數據](../runs/zhuo-round2/summary.json)

**動作與重現。** 核對補充資料表 S2、固定版本程式與資料雜湊，重跑原作者切分，再逐折保存 Matbench 預測。兩個原作者試算表僅需下載到本機工作目錄。由 repo 根目錄執行，輸出目錄須是新的。

```bash
mkdir -p final_project/work/zhuo
for file in Training_Set.xlsx elements.xlsx; do
  curl -fL "https://raw.githubusercontent.com/yzhuo33/BandGapPredictor/903b373ee5b188a3a9253caa158c4e4253d892a5/$file" -o "final_project/work/zhuo/$file" || exit 1
done
final_project/.venv/bin/python -m pip install -r final_project/requirements-zhuo.txt
final_project/.venv/bin/python final_project/round2_zhuo.py --output final_project/work/zhuo-replay
```
