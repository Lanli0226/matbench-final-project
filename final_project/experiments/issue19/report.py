"""Render the issue 19 result tables from verify.py's report.json and the HGB baselines."""
import argparse
import json
import statistics
from pathlib import Path

# Same-input HGB references: MP gap from trent round2-mp; MP metal from baseline.py (this issue).
HGB_GAP = {"C132": 0.487782, "S146": 0.478473}


def hgb_metal(folder):
    out = {}
    for view in ("C132", "S146"):
        folds = json.loads((folder / view / "summary.json").read_text(encoding="utf-8"))["folds"]
        auc = [f["metrics"]["rocauc"] for f in folds]
        ba = [f["metrics"]["balanced_accuracy"] for f in folds]
        out[view] = dict(auc=statistics.mean(auc), auc_sd=statistics.stdev(auc), ba=statistics.mean(ba))
    return out


def hgb_folds(round2, metal):
    """Per-fold same-input HGB scores: MP gap MAE (trent round2-mp) and MP metal AUC (this issue)."""
    gap = json.loads((round2 / "verification.json").read_text(encoding="utf-8"))["scores_eV"]
    out = {"mp_gap": {v: [gap[k][f"fold_{i}"]["mae"] for i in range(5)] for v, k in (("C132", "composition"), ("S146", "local"))},
           "mp_is_metal": {}}
    for v in ("C132", "S146"):
        folds = json.loads((metal / v / "summary.json").read_text(encoding="utf-8"))["folds"]
        out["mp_is_metal"][v] = [f["metrics"]["rocauc"] for f in sorted(folds, key=lambda f: f["fold"])]
    return out


def fmt(x, d=4):
    return "—" if x is None else f"{x:.{d}f}"


def main(report, hgb, out, round2):
    r = json.loads(report.read_text(encoding="utf-8"))
    res, folds = r["results"], r["folds"]
    metal_hgb = hgb_metal(hgb)

    def cost(task, view):
        rows = folds[task][view]
        return (statistics.mean(x["fit_s"] for x in rows), statistics.mean(x["predict_s"] for x in rows),
                max(x["peak_vram"] for x in rows) / 2**30)

    lines = ["# Issue #19 P1 結果（TabPFN v3.5，官方五折，seed 5910）", "",
             f"驗證器重算 {r['jobs']}/20 個外折。平均為五折等權，SD 為折間樣本 SD（ddof=1）。",
             "單一模型 seed，不能與神經網路的三 seed SD 混用。官方折曾用於先前實驗，屬探索性 benchmark。", "",
             "## MP gap（迴歸，MAE 以 clip(pred, 0) 計）", "",
             "| Representation | MAE (eV) | Fold SD | RMSE | Δ vs same-input HGB | fit / predict (s) | Peak VRAM (GiB) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for view in ("C132", "S146"):
        m = res["mp_gap"][view]
        f, p, v = cost("mp_gap", view)
        lines.append(f"| {view} | {fmt(m['mae']['mean'])} | {fmt(m['mae']['fold_sd'])} | {fmt(m['rmse']['mean'])} | "
                     f"{m['mae']['mean'] - HGB_GAP[view]:+.4f} | {f:.0f} / {p:.0f} | {v:.2f} |")
    d = res["mp_gap"]["S146_minus_C132"]["mae"]
    lines += ["", f"S146 − C132 ΔMAE = {d['mean']:+.4f} eV（fold SD {d['fold_sd']:.4f}；元素集合 cluster bootstrap 95% CI "
              f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]；{d['improved_folds']}/5 折改善）。", "",
              "## MP is metal（分類，正類 = metal）", "",
              "| Representation | ROC-AUC | Fold SD | BA@0.5 | Brier | Δ AUC vs same-input HGB | fit / predict (s) | Peak VRAM (GiB) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for view in ("C132", "S146"):
        m = res["mp_is_metal"][view]
        f, p, v = cost("mp_is_metal", view)
        lines.append(f"| {view} | {fmt(m['auc']['mean'])} | {fmt(m['auc']['fold_sd'])} | {fmt(m['ba']['mean'])} | "
                     f"{fmt(m['brier']['mean'])} | {m['auc']['mean'] - metal_hgb[view]['auc']:+.4f} | {f:.0f} / {p:.0f} | {v:.2f} |")
    for metric in ("auc", "ba"):
        d = res["mp_is_metal"]["S146_minus_C132"][metric]
        lines.append(f"\nS146 − C132 Δ{metric.upper()} = {d['mean']:+.4f}（fold SD {d['fold_sd']:.4f}；95% CI "
                     f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]；{d['improved_folds']}/5 折改善）。")
    paired = hgb_folds(round2, hgb)
    lines += ["", "## TabPFN − 同表示 HGB（同官方折、逐折配對）", "",
              "| Task | Representation | 逐折差 | 平均 ± fold SD | TabPFN 較佳折數 |", "|---|---|---|---:|---:|"]
    for task, metric, better in (("mp_gap", "mae", -1), ("mp_is_metal", "auc", 1)):
        for view in ("C132", "S146"):
            t = sorted(folds[task][view], key=lambda x: x["fold"])
            d = [x["metrics"][metric] - h for x, h in zip(t, paired[task][view], strict=True)]
            lines.append(f"| {task} {metric.upper()} | {view} | {', '.join(f'{v:+.4f}' for v in d)} | "
                         f"{statistics.mean(d):+.4f} ± {statistics.stdev(d):.4f} | {sum(v * better > 0 for v in d)}/5 |")
    lines += ["", "## 同表示 HGB 參考", "",
              "| Task | C132 | S146 | 來源 |", "|---|---:|---:|---|",
              f"| MP gap MAE | {HGB_GAP['C132']:.4f} | {HGB_GAP['S146']:.4f} | trent `runs/round2-mp/` |",
              f"| MP metal AUC | {metal_hgb['C132']['auc']:.4f} ± {metal_hgb['C132']['auc_sd']:.4f} | "
              f"{metal_hgb['S146']['auc']:.4f} ± {metal_hgb['S146']['auc_sd']:.4f} | 本 issue `baseline.py`（trent 固定規格） |",
              "", "## MP gap 分層 MAE（五折平均）", "", "| Bin | C132 MAE | S146 MAE | C132 貢獻 | S146 貢獻 |",
              "|---|---:|---:|---:|---:|"]
    for b in ("zero", "0_to_0.5", "0.5_to_3", "above_3"):
        vals = {v: [x["slices"][b] for x in folds["mp_gap"][v]] for v in ("C132", "S146")}
        mae = {v: statistics.mean(s["mae"] for s in vals[v]) for v in vals}
        con = {v: statistics.mean(s["mae_contribution"] for s in vals[v]) for v in vals}
        lines.append(f"| {b} | {mae['C132']:.4f} | {mae['S146']:.4f} | {con['C132']:.4f} | {con['S146']:.4f} |")
    lines += ["", "## MP metal 非金屬誤判率（依 gap bin，評分後診斷）", "", "| Bin | C132 | S146 |", "|---|---:|---:|"]
    for b in ("0_to_0.5", "0.5_to_3", "above_3"):
        row = []
        for v in ("C132", "S146"):
            s = [x["slices"][b] for x in folds["mp_is_metal"][v]]
            n = sum(x["n_nonmetal"] for x in s)
            row.append(sum(x["false_metal"] for x in s) / n if n else None)
        lines.append(f"| {b} | {fmt(row[0])} | {fmt(row[1])} |")
    out.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--hgb", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--round2", type=Path, required=True, help="trent runs/round2-mp")
    a = cli.parse_args()
    main(a.report, a.hgb, a.out, a.round2)
