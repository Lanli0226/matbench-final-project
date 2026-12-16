"""Report whether a fixed train-only e-means representation helps the RF task."""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[2]


def report(output):
    output = output.resolve()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    checked = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if not checked["verified"]:
        raise ValueError("Independent verification must pass before reporting")
    suffix = "" if output.name == "official-fivefold" else "-" + output.name
    report_path = TASK_ROOT / "reports" / f"e_means_classification{suffix}.md"
    figures = TASK_ROOT / "analyses/figures/rf_e_means" / output.name
    figures.mkdir(parents=True, exist_ok=True)

    def link(path):
        return Path(os.path.relpath(path, report_path.parent)).as_posix()

    means, stds = summary["mean"], summary["seed_mean_std_ddof0"]
    keys = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
    table = ["| 指標 | A：原 RF，跨種子均值 ± SD | B：RF＋e-means 距離，跨種子均值 ± SD | 配對差：均值 ± 跨種子 SD（百分點） |", "|---|---:|---:|---:|"]
    for key in keys:
        delta = [row["B"][key]-row["A"][key] for row in summary["per_seed_means"].values()]
        table.append(f'| {key} | {means["A"][key]:.6f} ± {stds["A"][key]:.6f} | {means["B"][key]:.6f} ± {stds["B"][key]:.6f} | {100*np.mean(delta):+.3f} ± {100*np.std(delta,ddof=0):.3f} |')
    fold_table = ["| Fold | A：三種子平均 BA | B：三種子平均 BA | 配對差 ± 跨種子 SD（百分點） |", "|---|---:|---:|---:|"]
    folds = [f"fold_{i}" for i in range(5)]
    for fold in folds:
        rows = [r for r in summary["folds"] if r["fold"] == fold]
        a = np.mean([r["A"]["balanced_accuracy"] for r in rows])
        b = np.mean([r["B"]["balanced_accuracy"] for r in rows])
        sd = np.std([r["delta_B_minus_A"]["balanced_accuracy"] for r in rows],ddof=0)
        fold_table.append(f'| {fold} | {a:.6f} | {b:.6f} | {100*(b-a):+.3f} ± {100*sd:.3f} |')
    if summary["descriptive_tie"]:
        conclusion = "差異落在折間波動內，依事前規則視為平手；此固定設定沒有改善證據。"
    elif summary["paired_ba_mean"] > 0:
        conclusion = "此固定分群表示的平均 BA 有改善，方向超過事前描述性誤差門檻；仍非獨立保留測試或顯著性證據。"
    else:
        conclusion = "此固定分群表示降低平均 BA，方向超過事前描述性誤差門檻；不建議將它加入目前 RF。"
    plt.rcParams.update({"font.size":10,"figure.dpi":120})
    fig, axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for seed in manifest["seeds"]:
        values = [next(r["delta_B_minus_A"]["balanced_accuracy"] for r in summary["folds"] if r["seed"]==seed and r["fold"]==fold)*100 for fold in folds]
        axes[0].plot(range(5),values,"o--",label=f"Seed {seed}")
    axes[0].axhline(0,color="black",linewidth=1)
    axes[0].set(xticks=range(5),xticklabels=folds,xlabel="Official test fold",ylabel="BA(B) - BA(A) [percentage points]",title="RF + 16 e-means distances vs original RF")
    axes[0].legend(fontsize=9)
    differences = np.array([[100*(row["B"][key]-row["A"][key]) for key in keys] for row in summary["per_seed_means"].values()])
    axes[1].errorbar(range(4),differences.mean(axis=0),yerr=differences.std(axis=0,ddof=0),fmt="o",capsize=5)
    axes[1].axhline(0,color="black",linewidth=1)
    axes[1].set(xticks=range(4),xticklabels=["BA","ROC AUC","Accuracy","F1"],ylabel="B - A [percentage points]",title="Mean +/- SD across three seed-level fold means")
    fig.savefig(figures / "paired_differences.png",dpi=160)
    plt.close(fig)
    seconds = [r["representation_seconds"] for r in summary["folds"]]
    text = f'''# e-means 能否幫助目前的金屬分類？

日期：2026-11-26。**結論：{conclusion}**

## 它是分群方法，分類效益需要實測

使用者提供的是 Faiss 的 [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)，用於加速 k-means 型分群。它不直接用金屬／非金屬標籤學分類，作者所述速度／分群 loss 效益不等於分類準確率提升。

本次實際使用官方 **faiss-cpu {manifest["faiss_cpu"]} 發布版**的 NumpyEmeans，而不是宣稱執行當前 main。發布版 commit 為 `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a`；[使用者連結當時的 main](https://github.com/facebookresearch/faiss/tree/0c0f203669a5b7493260b268351280064f8fe561/contrib/e_means) 已新增部分原生 helper 與不同 revival 行為，無法只替換 Python 檔就搭配舊 wheel。版本差異使本輪不能代表最新 main 的效果。

## 只用原資料，改一個分群表示開關

- 原 **4,921 筆、原 132 欄 Magpie**、原金屬標籤、官方五折及三個種子 5910／5911／5912；沒有新增材料、物性表或其他任務標籤。
- A：原 132 欄 → 500 棵 RF。B：原 132 欄保持原值，另加 **16 欄由原資料導出的群中心平方距離** → 同一 RF。B 的總維度是 148，並非宣稱特徵數沒變。
- 每折只以訓練列 fit StandardScaler，再用標準化訓練資料 fit e-means，固定 **16 群、5 passes**。測試資料只 transform 與計算到固定中心的距離，不參與 scaler、分群或任何標籤映射。
- 未直接使用 train 回傳的群編號作分類答案。分群不讀標籤，RF 仍只用該折訓練標籤；完整 16 中心距離另行計算，沒有誤把最近中心的一個距離當成 16 欄。
- 兩組都明確固定每次分裂 **11 個候選欄位**，與原 132 欄 sqrt 規則的有效數量相同。其他 RF 參數、500 棵樹、bootstrap、種子與 `p>0.5` 門檻相同。A 重跑與舊基準機率／硬標籤吻合。
- 實際完成 **30 次 RF 訓練＋15 次訓練折分群**，沒有調參或追加 k 搜尋。[事前規格]({link(TASK_ROOT / 'reports/e_means_protocol.md')}) 在正式訓練前固定。

## 結果與配對差

{chr(10).join(table)}

每個種子先取五折平均，表中 SD 是三個種子均值的母體 SD（ddof=0），不是五折間 SD 或信賴區間。

{chr(10).join(fold_table)}

五個逐折 BA 差先跨種子平均後，差值均值為 **{100*summary["paired_ba_mean"]:+.3f} 個百分點**，折間樣本 SD（ddof=1）為 **{100*summary["paired_ba_fold_sd_ddof1"]:.3f} 個百分點**。事前規則：均值絕對值不超過此 SD 時視為平手。{conclusion} 此為描述性規則，五折訓練集重疊，不能當成正式等效或顯著性檢定。

![e-means 分群表示的配對分類差異]({link(figures / 'paired_differences.png')})

## 如何解讀

目前距離區塊是原 132 欄的重新表達，沒有新增與金屬標籤有關的物理測量。群中心最佳化的是向量距離，不是金屬分類損失；得到更低分群 loss，也不保證更高 BA 或 AUC。固定候選欄位數時，新增的 16 欄也會重新分配 RF 分裂機會，可能引入冗餘或不適合此任務的幾何表示；本輪沒有額外消融證實哪個機制造成差距。

本輪沒有 Lloyd k-means 對照，不能判定 e-means 的最佳化方式是否優於一般分群。本資料每折約 3,936 筆，遠小於作者主要大型向量效能場景；scaler＋分群＋距離計算在本機平均約 **{np.mean(seconds):.3f} 秒／折**，這不是 e-means 相對 k-means 的加速比，也不是跨硬體保證。

這份結果只適用於當前版本、固定 16 群／5 passes、Magpie 空間及 RF 距離特徵用法。不據此宣稱所有 e-means 分類用途都有效或無效；也不在看到結果後更換 k、特徵縮放或分類門檻。

## 證據、來源與重跑

- 三項小型檢查通過：CPU 分群可執行、每個中心都有正確距離欄、測試 transform 不改 scaler、RF 候選數固定與異常欄位拒絕。
- [獨立驗算]({link(output / 'verification.json')}) 重讀官方標籤、切分與原矩陣，核對 3 × 4,921 筆樣本、15 個配對 folds、scaler 均值／方差與 train IDs；30 次 RF 完成事件完整。
- 原基準矩陣與預測的 SHA256 不變；[manifest]({link(output / 'manifest.json')}) 保存原始檔、程式、鎖檔與 Faiss 模組指紋，[summary]({link(output / 'summary.json')}) 保存各折與跨種子數據。每折保存 centers／scaler、A/B 機率與指標。
- Faiss 是新增的選用軟體依賴；其他原鎖定套件版本逐一核對不變。原 RF 及單調實驗的舊鎖檔仍保留在各自 provenance。此處的「只用原資料」不代表不能安裝實作該方法所需的軟體。
- 已使用過的官方測試集仍屬探索性基準，沒有全新保留測試集，也未完成最新 main／原論文速度重現。
- 重跑請依[任務 README]({link(TASK_ROOT / 'README.md')})使用 `--extra e-means` 與新的輸出目錄，避免覆蓋舊證據。

主要來源：[官方發布版 README](https://github.com/facebookresearch/faiss/blob/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means/README.md)、[CPU 原始碼](https://github.com/facebookresearch/faiss/blob/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means/e_means.py)、[PyPI 發布版](https://pypi.org/project/faiss-cpu/1.16.0/)。OpenAI Codex 協助查證、程式、執行與獨立驗算。本輪未 commit／push。
'''
    report_path.write_text(text,encoding="utf-8")
    print(report_path)
    print(conclusion)
    print(f'BA A={means["A"]["balanced_accuracy"]:.6f}; B={means["B"]["balanced_accuracy"]:.6f}; delta={100*summary["paired_ba_mean"]:+.3f} pp')


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    report(parser.parse_args().output)
