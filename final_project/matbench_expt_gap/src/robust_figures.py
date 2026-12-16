"""Issue #12 robustness figures from summary.json (no model code).

usage: robust_figures.py SUMMARY_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

run, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
s = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.size': 12})
SPLITS = [('s5913', '#1f5fa8'), ('s5914', '#d07a1f'), ('s5915', '#3a8a3a')]


def panel(ax, rows, label):
    """rows: [(display, block)] where block has mean, ci95_pooled, per_split{n: {mean, ci95}}."""
    for i, (_, b) in enumerate(rows):
        for (n, color), dy in zip(SPLITS, (-0.24, -0.08, 0.08)):
            v = b['per_split'][n]
            ax.errorbar(v['mean'], i + dy, xerr=[[v['mean'] - v['ci95']['lo']], [v['ci95']['hi'] - v['mean']]],
                        fmt='o', ms=4, color=color, capsize=3, label=n if i == 0 else None)
        c = b['ci95_pooled']
        ax.errorbar(b['mean'], i + 0.24, xerr=[[b['mean'] - c['lo']], [c['hi'] - b['mean']]],
                    fmt='D', color='black', capsize=4, label='pooled' if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r for r, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel(label)
    ax.grid(axis='x', alpha=.3)


# 1. outer MAE per split and pooled
m = s['methods']
rows = [('A: direct HGB', m['A']['mae']), ('T: direct TabPFN (= S)', m['T']['mae']), ('B: hurdle HGB', m['B']['mae']),
        ("B': hurdle HGB, tuned rule", m['Bp']['mae']), ('TB: hurdle TabPFN', m['TB']['mae']),
        ('Oracle gate (diagnostic)', m['abl4_oracle']['mae'])]
fig, ax = plt.subplots(figsize=(10, 5.5))
panel(ax, rows, 'Outer test MAE (eV), mean of 5 folds; bars = element-set bootstrap 95% CI')
ax.set_title('Three new grouped splits: B ties the best direct model S (= T);\nTabPFN hurdle TB is lowest in every split')
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(out / 'robust_mae_by_split.png', dpi=150)

# 2. pre-registered paired differences
d = s['deltas']
rows = [('B - S (primary)', d['B-S']['mae']), ('B - A', d['B-A']['mae']), ("B' - B", d['Bp-B']['mae']),
        ('TB - T', d['TB-T']['mae']), ('TB - B', d['TB-B']['mae'])]
fig, ax = plt.subplots(figsize=(10, 5))
panel(ax, rows, 'Paired difference in outer MAE (eV); < 0 means the first method is better')
ax.axvline(0, color='grey', lw=1)
ax.set_title('B - S ties; B beats A and TB beats T and B in every split;\n'
             "B' gains only when pooled")
ax.legend(loc='lower left')
fig.tight_layout()
fig.savefig(out / 'robust_deltas.png', dpi=150)
print('figures written to', out)
