"""Four figures that explain the training data. Only fold 1's training pools are read, never its test rows.

  1 labels      how band gaps are distributed in the measured and the DFT data
  2 elements    mean DFT gap of materials that contain each element
  3 measured    measured vs DFT gap for formulas present in both
  4 distance    same formula, different crystals: gap against nearest-atom distance
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID = "#1B2333", "#5A6478", "#E3E7EE"
DFT, MEASURED = "#009080", "#C97A12"
RAMP = LinearSegmentedColormap.from_list("gap", ["#E6F4F1", "#8CCFC4", "#009080", "#00423B"])
SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
           "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu").split()


def cell_of(z):
    """Row and column in the 18-column periodic table; f block in rows 8 and 9."""
    if 57 <= z <= 71:
        return 8, z - 54
    if 89 <= z <= 103:
        return 9, z - 86
    for row, (first, last) in enumerate([(1, 2), (3, 10), (11, 18), (19, 36), (37, 54), (55, 86), (87, 118)], 1):
        if first <= z <= last:
            k = z - first + 1
            if row == 1:
                return row, 1 if z == 1 else 18
            if row in (2, 3):
                return row, k if k <= 2 else k + 10
            return row, k if row < 6 or k <= 2 else k - 14


def formula(z, amount):
    amount = np.asarray(amount, float)
    return tuple(sorted((int(a), round(float(b), 5)) for a, b in zip(z, amount / amount.sum())))


def clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AEB6C4")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mp", type=Path, help="mp_gap fold1.npz")
    parser.add_argument("expt", type=Path, help="expt_gap fold1.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Calibri", "Arial", "DejaVu Sans"], "font.size": 14, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlesize": 15, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.titlecolor": INK})
    with np.load(args.mp) as d:
        mp = {k: d[k] for k in ("z", "y", "offsets", "dist")}
    with np.load(args.expt) as d:
        ex = {k: d[k] for k in ("z", "y", "offsets", "amount")}
    crystals = [np.unique(p, return_counts=True) for p in np.split(mp["z"], mp["offsets"][1:-1])]
    mp_y, ex_y = mp["y"].astype(float), ex["y"].astype(float)
    facts = {}

    # 1 labels
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    edges = np.arange(0, 12.5, 0.5)
    for ax, y, color, title in ((axes[0], ex_y, MEASURED, "Measured gaps"), (axes[1], mp_y, DFT, "DFT gaps (MP)")):
        zero = 100 * np.mean(y == 0)
        share = [100 * np.mean((y > lo) & (y <= hi)) for lo, hi in zip(edges[:-1], edges[1:])]
        ax.bar(-0.55, zero, width=0.75, color=MUTED)
        ax.bar(edges[:-1] + 0.25, share, width=0.42, color=color)
        ax.text(0.0, zero - 1, f"{zero:.0f}% have gap = 0", va="top", fontsize=14)
        wide = 100 * np.mean(y > 3)
        ax.plot([3, 3], [0, 24], color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(3.15, 22, f"{wide:.0f}% above 3 eV", fontsize=14)
        ax.set_title(f"{title}, n = {len(y):,}")
        ax.set_xlabel("Band gap (eV)")
        ax.set_xlim(-1.1, 12.2)
        ax.set_xticks([-0.55, 2, 4, 6, 8, 10, 12], ["0", "2", "4", "6", "8", "10", "12"])
        clean(ax)
        facts[title] = dict(n=len(y), zero_percent=zero, wide_percent=wide)
    axes[0].set_ylabel("Share of training samples (%)")
    fig.tight_layout(w_pad=2)
    save(fig, args.out, "1-label-distribution")

    # 2 elements
    by_element = defaultdict(list)
    for (z, _), y in zip(crystals, mp_y):
        for a in z:
            by_element[int(a)].append(y)
    means = {z: float(np.mean(v)) for z, v in by_element.items() if len(v) >= 50}
    top = max(means.values())
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for z in range(1, 95):
        row, col = cell_of(z)
        y0 = row + (0.35 if row >= 8 else 0)
        value = means.get(z)
        face = RAMP(value / top) if value is not None else "#F1F2F5"
        ax.add_patch(plt.Rectangle((col + 0.03, y0 + 0.03), 0.94, 0.94, facecolor=face, linewidth=0))
        ink = "white" if value is not None and value / top > 0.57 else INK
        ax.text(col + 0.5, y0 + 0.4, SYMBOLS[z - 1], ha="center", va="center", fontsize=12.5, fontweight="bold",
                color=ink if value is not None else "#9AA2B1")
        if value is not None:
            ax.text(col + 0.5, y0 + 0.76, f"{value:.1f}", ha="center", va="center", fontsize=9.5, color=ink)
    ax.set_xlim(1, 19)
    ax.set_ylim(10.4, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, top), cmap=RAMP), ax=ax, orientation="horizontal",
                       fraction=0.035, pad=0.02, aspect=45)
    bar.set_label("Mean DFT band gap of training materials containing the element (eV); grey: fewer than 50 materials")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    save(fig, args.out, "2-elements")
    ranked = sorted(means, key=means.get, reverse=True)
    facts["elements_highest"] = {SYMBOLS[z - 1]: round(means[z], 2) for z in ranked[:6]}
    facts["elements_lowest"] = {SYMBOLS[z - 1]: round(means[z], 2) for z in ranked[-6:]}

    # 3 measured vs DFT
    groups = defaultdict(list)
    for (z, c), y in zip(crystals, mp_y):
        groups[formula(z, c)].append(y)
    pairs = []
    for z, a, y in zip(np.split(ex["z"], ex["offsets"][1:-1]), np.split(ex["amount"], ex["offsets"][1:-1]), ex_y):
        key = formula(z, a)
        if key in groups:
            pairs.append((float(np.median(groups[key])), y))
    pairs = np.array(pairs)
    both = pairs[(pairs > 0).all(1)]
    shift = float(np.median(both[:, 1] - both[:, 0]))
    r = float(np.corrcoef(both.T)[0, 1])
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.scatter(both[:, 0], both[:, 1], s=26, color=DFT, alpha=0.45, linewidths=0)
    ax.plot([0, 9], [0, 9], color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(7.5, 6.6, "equal", rotation=33, fontsize=13, color=MUTED)
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 14)
    ax.set_xlabel("DFT band gap in MP (eV)")
    ax.set_ylabel("Measured band gap (eV)")
    ax.set_title(f"{len(both):,} formulas with a gap in both sets")
    ax.text(0.3, 13.6, f"correlation r = {r:.2f}\nmeasured is {shift:.2f} eV higher (median)", fontsize=14, va="top")
    clean(ax, "both")
    save(fig, args.out, "3-measured-vs-dft")
    facts["measured_vs_dft"] = dict(matched=len(pairs), both_positive=len(both), r_positive=r, median_shift_eV=shift,
                             metal_label_agreement=float(np.mean((pairs[:, 0] == 0) == (pairs[:, 1] == 0))))

    # 4 distance
    dist = np.where(mp["dist"] > 0, mp["dist"], np.inf).min(1)
    examples = (("Carbon (C)", {6: 1}, (1.36, 1.62), [(1.47, 0.35, "graphite-like layers"), (1.505, 4.25, "diamond-like")]),
                ("Germanium dioxide (GeO$_2$)", {32: 1, 8: 2}, (1.70, 1.95), [(1.80, 3.75, "4 O around each Ge"), (1.87, 1.8, "6 O around each Ge")]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, want, xlim, notes) in zip(axes, examples):
        total = sum(want.values())
        key = tuple(sorted((z, round(n / total, 5)) for z, n in want.items()))
        points = [(float(np.mean(dist[lo:hi])), y) for (z, c), lo, hi, y in
                  zip(crystals, mp["offsets"][:-1], mp["offsets"][1:], mp_y) if formula(z, c) == key]
        points = np.array(points)
        ax.scatter(points[:, 0], points[:, 1], s=90, color=DFT, alpha=0.6, edgecolors="white", linewidths=1.2)
        for x, y, label in notes:
            ax.text(x, y, label, fontsize=13, color=MUTED, ha="center")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.2, 5)
        ax.set_title(f"{title}: {len(points)} crystals")
        ax.set_xlabel("Nearest-atom distance, mean over atoms (Å)")
        clean(ax, "both")
        facts[f"distance_{title.split(' (')[0]}"] = np.round(points[np.argsort(points[:, 1])], 2).tolist()
    axes[0].set_ylabel("DFT band gap (eV)")
    fig.tight_layout(w_pad=2)
    save(fig, args.out, "4-same-formula")
    carbon = np.array(facts["distance_Carbon"])
    fig, ax = plt.subplots(figsize=(5, 3.9))
    ax.scatter(carbon[:, 0], carbon[:, 1], s=90, color=DFT, alpha=0.6, edgecolors="white", linewidths=1.2)
    ax.text(1.445, 0.3, "graphite-like", fontsize=15, color=MUTED)
    ax.text(1.53, 4.3, "diamond-like", fontsize=15, color=MUTED, ha="right")
    ax.set_xlim(1.38, 1.6)
    ax.set_ylim(-0.2, 5)
    ax.set_xlabel("Nearest-atom distance (Å)")
    ax.set_ylabel("DFT band gap (eV)")
    ax.set_title("14 crystals, one formula: C")
    clean(ax, "both")
    save(fig, args.out, "4a-carbon")
    ranges = [max(v) - min(v) for v in groups.values() if len(v) > 1]
    facts["same_formula"] = dict(formulas_with_several_crystals=len(ranges),
                                 share_range_above_half_eV=float(np.mean(np.array(ranges) > 0.5)))
    (args.out / "facts.json").write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=1)[:2500])


if __name__ == "__main__":
    main()
