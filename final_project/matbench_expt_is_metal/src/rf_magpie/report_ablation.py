"""Write the single-variable monotonicity ablation report from verified artifacts."""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASK_ROOT = Path(__file__).resolve().parents[2]


def report(output):
    output = output.resolve()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    verified = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if not verified["verified"]:
        raise ValueError("Independent verification must pass")
    filename = "rf_monotonic_ablation.md" if output.name == "official-fivefold" else f"rf_monotonic_ablation-{output.name}.md"
    report_path = TASK_ROOT / "reports" / filename
    figures = TASK_ROOT / "analyses/figures/rf_monotonic" / output.name
    figures.mkdir(parents=True, exist_ok=True)

    def link(path):
        return Path(os.path.relpath(path, report_path.parent)).as_posix()

    means, stds = summary["mean"], summary["seed_mean_std_ddof0"]
    keys = ["balanced_accuracy", "roc_auc", "accuracy", "f1"]
    names = ["Balanced accuracy", "Probability ROC AUC", "Accuracy", "F1"]
    table = ["| 指標 | A：原 RF，跨種子平均 ± SD | B：單調 RF，跨種子平均 ± SD | B − A：平均 ± 跨種子 SD（百分點） |", "|---|---:|---:|---:|"]
    for key, name in zip(keys, names):
        paired_seed_values = [v["B"][key] - v["A"][key] for v in summary["per_seed_means"].values()]
        paired_seed_sd = float(np.std(paired_seed_values, ddof=0))
        table.append(f'| {name} | {means["A"][key]:.6f} ± {stds["A"][key]:.6f} | {means["B"][key]:.6f} ± {stds["B"][key]:.6f} | {100 * (means["B"][key]-means["A"][key]):+.4f} ± {100 * paired_seed_sd:.4f} |')
    fold_table = ["| Fold | A：三種子平均 BA | B：三種子平均 BA | 配對差：平均 ± 跨種子 SD（百分點） |", "|---|---:|---:|---:|"]
    fold_deltas = []
    folds = [f"fold_{i}" for i in range(5)]
    seeds = manifest["seeds"]
    for fold in folds:
        rows = [r for r in summary["folds"] if r["fold"] == fold]
        a = np.mean([r["A"]["balanced_accuracy"] for r in rows])
        b = np.mean([r["B"]["balanced_accuracy"] for r in rows])
        fold_deltas.append(b-a)
        sd = np.std([r["delta_B_minus_A"]["balanced_accuracy"] for r in rows], ddof=0)
        fold_table.append(f'| {fold} | {a:.6f} | {b:.6f} | {100*(b-a):+.3f} ± {100*sd:.3f} |')
    assert np.isclose(np.mean(fold_deltas), summary["paired_ba_mean"])
    plt.rcParams.update({"font.size": 10, "figure.dpi": 120})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for seed in seeds:
        values = [next(r["delta_B_minus_A"]["balanced_accuracy"] for r in summary["folds"] if r["seed"] == seed and r["fold"] == fold) * 100 for fold in folds]
        axes[0].plot(range(5), values, "o--", label=f"Seed {seed}", alpha=.8)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set(xticks=range(5), xticklabels=folds, xlabel="Official test fold", ylabel="BA(B) - BA(A) [percentage points]", title="One changed parameter: electronegativity-range constraint")
    axes[0].legend(fontsize=9)
    positions = np.arange(len(keys))
    delta_matrix = np.array([[100*(summary["per_seed_means"][str(seed)]["B"][key] - summary["per_seed_means"][str(seed)]["A"][key]) for key in keys] for seed in seeds])
    axes[1].errorbar(positions, delta_matrix.mean(axis=0), yerr=delta_matrix.std(axis=0, ddof=0), fmt="o", capsize=5)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set(xticks=positions, xticklabels=["BA", "ROC AUC", "Accuracy", "F1"], ylabel="B - A [percentage points]", title="Mean +/- SD across three seed-level fold means")
    fig.savefig(figures / "paired_differences.png", dpi=160)
    plt.close(fig)
    all_up = sum(value > 0 for value in fold_deltas)
    all_down = sum(value < 0 for value in fold_deltas)
    diagnosis_a = sum(r["A"]["monotonic_diagnostic"]["violations"] for r in summary["folds"])
    diagnosis_b = sum(r["B"]["monotonic_diagnostic"]["violations"] for r in summary["folds"])
    outcome = "差異落在折間波動內，視為平手；本輪未支持加上此限制可穩定改善模型。" if summary["descriptive_tie"] else ("平均差超過本輪配對差的折間 SD，描述性方向為改善；仍不等同獨立測試或統計顯著證據。" if summary["paired_ba_mean"] > 0 else "平均差超過本輪配對差的折間 SD，描述性方向為退步；此限制在目前設定下沒有幫助。")
    seed_table = ["| 種子 | A：五折平均 BA | B：五折平均 BA | B − A（百分點） |", "|---|---:|---:|---:|"]
    for seed in seeds:
        row = summary["per_seed_means"][str(seed)]
        seed_table.append(f'| {seed} | {row["A"]["balanced_accuracy"]:.6f} | {row["B"]["balanced_accuracy"]:.6f} | {100*(row["B"]["balanced_accuracy"]-row["A"]["balanced_accuracy"]):+.3f} |')
    text = f'''# 只限制電負度差，能否改善金屬分類？

日期：2026-11-26。**結論：{outcome}**

## 問題與物理假說

在 RF/Magpie 基準上，只檢驗一個近似假說：較大的元素電負度差可能對應較強的異極性成鍵與電荷局域化，因而限制模型在其他描述子固定時，金屬機率隨電負度差增加只能下降或持平。

這是模型先驗而非普遍物理定律；金屬性仍受到電子填充、能帶、結構與磁性等因素影響。本輪沒有對任一材料直接強制指定金屬／非金屬答案。

## 單變因設計：完全使用原資料

- 原 **4,921 筆** `matbench_expt_is_metal`、原 **132 欄** Magpie、相同官方五折、原標籤與樣本順序。
- 唯一差異是 `monotonic_cst`：A 為 None；B 只在既有 `MagpieData range Electronegativity`（索引 {manifest["selected_column"]}）設定 −1，其餘欄位皆 0。**沒有新增離子性欄位、樣本、物性表、其他任務標籤或外部材料資料。**
- 兩組同為 500 棵 RF、gini、sqrt、bootstrap=True、2 jobs；相同種子 5910、5911、5912。兩組都重新跑 15 次，合計 **30 次訓練**，不調參、不早停、不選種子、不更動 `P(metal)>0.5` 門檻。
- A 的全部重跑機率均與前次保存基準吻合（浮點容差 1e−12），硬標籤一致；本輪不是把搬移或環境差異誤當單調限制效果。
- [事前規格]({link(TASK_ROOT / 'reports/rf_monotonic_protocol.md')}) 在訓練前固定；[sklearn 官方 API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) 說明約束作用於正類機率，本任務正類為金屬。

## 主要結果

{chr(10).join(table)}

每個種子先取五折平均，表中 ± 為三個種子均值的母體 SD（ddof=0），不是信賴區間，也不是五折間變異。

{chr(10).join(seed_table)}

## 配對差與誤差判讀

{chr(10).join(fold_table)}

三種子平均後的五個逐折 BA 差，其平均為 **{100*summary["paired_ba_mean"]:+.3f} 個百分點**，折間樣本 SD（ddof=1）為 **{100*summary["paired_ba_fold_sd_ddof1"]:.3f} 個百分點**。五折中 {all_up} 折為正、{all_down} 折為負。

事前規則是「若平均差絕對值不超過配對差的折間 SD，則視為平手」。{outcome} 這個規則僅作描述，五折訓練集重疊、三個種子使用相同資料，不能解讀成正式顯著性檢定。

![單變因模型的逐折與跨種子配對差]({link(figures / 'paired_differences.png')})

## 約束有效，不代表物理假說已被證實

執行時對每個模型，用原訓練折 16 筆資料作錨點、掃描 17 個訓練範圍內的電負度差值。A 共記錄 {diagnosis_a} 次機率上升，B 為 **{diagnosis_b} 次**，符合所要求的非遞增形狀。

這些網格點只用於軟體行為檢查，沒有加入訓練或測試分數。電負度差與其他 Magpie 統計互相依賴，只改這一欄可能不是一個真實化學式；因此單調檢查通過不代表真實材料遵守此規律。

原 Magpie 已含 min／max／range 等電負度資訊，本次沒有增加物理資訊，只縮小模型可表達的函數集合。單次基準上的分數差異不足以證明此先驗能普遍改善泛化，也不能據此排除其他物理機制。此輪結束後不再根據相同測試結果改方向或換欄位。

## 已驗證、限制與重跑

- 兩項事前檢查通過：模型參數只有一項不同、特徵欄名／維度不符會被拒絕。
- [獨立驗算]({link(output / 'verification.json')}) 重讀官方原始標籤、切分與 A/B 預測；核對全部 3 × 4,921 筆材料、15 個配對 folds、30 次完成事件、所有分數、SD 與配對差。
- 原基準矩陣、環境與 15 份預測雜湊沒有變動；[manifest]({link(output / 'manifest.json')}) 記錄唯一參數變化、鎖檔與程式快照，[summary]({link(output / 'summary.json')}) 保存所有數字，[events]({link(output / 'events.jsonl')}) 保存 UTC 動作時間。環境沿用同一份 uv.lock，沒有新增依賴。
- 已看過前次官方基準結果，本次為公開已使用基準上的探索性消融，沒有新的保留測試集，也沒有完成物理規律驗證。資料沿用前次官方資料，不新增資料來源。
- 重跑方式見[任務 README]({link(TASK_ROOT / 'README.md')})；新輸出目錄不可覆蓋既有證據。

OpenAI Codex 協助固定規格、程式實作、執行、獨立驗算及報告整理。本輪沒有 commit／push。
'''
    report_path.write_text(text, encoding="utf-8")
    print(report_path)
    print(outcome)
    print(f'BA A={means["A"]["balanced_accuracy"]:.6f}; B={means["B"]["balanced_accuracy"]:.6f}; delta={100*summary["paired_ba_mean"]:+.3f} pp')


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
