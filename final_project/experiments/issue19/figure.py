"""P1 figure: TabPFN C132 vs S146 against same-input HGB and the neural models on MP.

Three panels on the same model order: MP gap MAE, MP metal ROC-AUC, same-composition polymorph
ranking accuracy. Colour encodes what the model sees: composition only vs crystal structure.
TabPFN values are read from runs/issue19; HGB and neural values are fixed published numbers.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMPOSITION, STRUCTURE = "#257de0", "#f47230"
# Published references (five-fold means; neural = three seeds).
HGB = {"mae": {"C132": 0.4878, "S146": 0.4785},  # runs/round2-mp/verification.json
       "auc": {"C132": 0.9494, "S146": 0.9548}}  # runs/issue19/hgb-metal
NEURAL = {"Transformer": dict(mae=0.3599, auc=0.9465, rank=0.0),  # reports/10-neural-results.md
          "CGCNN": dict(mae=0.2622, auc=0.9535, rank=0.717)}


def main(seeds, polymorph, out):
    s = json.loads(seeds.read_text(encoding="utf-8"))
    p = json.loads(polymorph.read_text(encoding="utf-8"))
    models = [
        ("HGB C132", COMPOSITION, HGB["mae"]["C132"], HGB["auc"]["C132"], None),
        ("HGB S146", STRUCTURE, HGB["mae"]["S146"], HGB["auc"]["S146"], None),
        ("Transformer", COMPOSITION, NEURAL["Transformer"]["mae"], NEURAL["Transformer"]["auc"], 0.0),
        ("CGCNN", STRUCTURE, NEURAL["CGCNN"]["mae"], NEURAL["CGCNN"]["auc"], NEURAL["CGCNN"]["rank"]),
        ("TabPFN C132", COMPOSITION, s["mp_gap"]["C132"]["mean"], s["mp_is_metal"]["C132"]["mean"],
         p["C132"]["all"]["acc_seed_mean"]),
        ("TabPFN S146", STRUCTURE, s["mp_gap"]["S146"]["mean"], s["mp_is_metal"]["S146"]["mean"],
         p["S146"]["all"]["acc_seed_mean"]),
    ]
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8a8f98", "axes.labelcolor": "#2b2f36",
                         "xtick.color": "#2b2f36", "ytick.color": "#2b2f36"})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    names = [m[0] for m in models]
    panels = [
        (axes[0], [m[2] for m in models], "MP gap MAE (eV)，越低越好", "{:.3f}", (0, 0.56)),
        (axes[1], [m[3] for m in models], "MP metal ROC-AUC，越高越好", "{:.3f}", (0.93, 0.985)),
        (axes[2], [None if m[4] is None else 100 * m[4] for m in models],
         "同組成晶型能隙排序正確率 (%)", "{:.1f}", (0, 100)),
    ]
    for ax, values, title, fmt, lim in panels:
        for y, (model, value) in enumerate(zip(models, values)):
            if value is None:
                ax.text(lim[0], y, "  未分析", va="center", fontsize=9, color="#8a8f98")
                continue
            ax.barh(y, value - lim[0], left=lim[0], height=0.62, color=model[1], edgecolor="white", linewidth=2)
            ax.text(value, y, " " + fmt.format(value), va="center", fontsize=9, color="#2b2f36")
        ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.14)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", color="#e3e6ea", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=COMPOSITION), plt.Rectangle((0, 0), 1, 1, color=STRUCTURE)]
    fig.legend(handles, ["只看化學組成", "含晶體結構資訊（S146 描述子或圖網路）"], loc="lower center", ncol=2,
               frameon=False, fontsize=10)
    fig.suptitle("TabPFN 3.5 在 MP：加入 14 欄結構描述子（S146）勝過 CGCNN，並能區分同組成晶型",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.075, "五折平均；TabPFN 與神經網路為三個 seed 平均。HGB AUC 欄 C132/S146 為本 issue 補跑；"
             "AUC 橫軸自 0.93 起。排序正確率：84,775 對同組成配對，預測平手算錯。", fontsize=8.5, color="#5b616b")
    fig.tight_layout(rect=(0, 0.11, 1, 0.93))
    fig.savefig(out, dpi=180)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True, type=Path)
    parser.add_argument("--polymorph", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.seeds, args.polymorph, args.out)
