"""Issue #10 figures from summary.json (no model code)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
s = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.size': 13})

# 1. MAE with group-bootstrap 95% CI
names = [('dummy_median', 'Dummy median'), ('RF', 'RF (tuned)'), ('CAT', 'CatBoost (tuned)'),
         ('A', 'A: direct HGB'), ('B', 'B: hurdle HGB'), ('abl4_oracle', 'Oracle gate (diagnostic)')]
fig, ax = plt.subplots(figsize=(10, 5.5))
for k, (protocol, color, dy) in enumerate([('grouped', '#1f5fa8', -0.17), ('official', '#d07a1f', 0.17)]):
    m = s['protocols'][protocol]['methods']
    for i, (key, _) in enumerate(names):
        v = m[key]['mae']
        ax.errorbar(v['mean'], i + dy, xerr=[[v['mean'] - v['ci95']['lo']], [v['ci95']['hi'] - v['mean']]],
                    fmt='o', color=color, capsize=4, label=protocol if i == 0 else None)
ax.set_yticks(range(len(names)), [n for _, n in names])
ax.invert_yaxis()
ax.set_xlabel('Test MAE (eV), mean of 3 seeds x 5 folds; bars = element-set bootstrap 95% CI')
ax.set_title('Hurdle B lowers test MAE by ~0.07 eV vs direct A\nin both outer splits; tuned RF/CatBoost do not beat A')
ax.legend(title='outer split', loc='lower right')
ax.grid(axis='x', alpha=.3)
fig.tight_layout()
fig.savefig(out / 'mae_by_method.png', dpi=150)

# 2. Error contribution by true class (zero / positive gap), grouped protocol
keys = [('A', 'A direct'), ('B', 'B hurdle'), ('abl1_swap_rule', 'B, other rule'),
        ('abl2_reg_all_rows', 'B, r on all rows'), ('abl3_no_classifier', 'B, no classifier')]
m = s['protocols']['grouped']['methods']
fig, ax = plt.subplots(figsize=(10, 5.5))
z = [m[k]['contrib_zero']['mean'] for k, _ in keys]
p = [m[k]['contrib_positive']['mean'] for k, _ in keys]
ax.barh(range(len(keys)), z, color='#7a7a7a', label='true gap = 0')
ax.barh(range(len(keys)), p, left=z, color='#1f5fa8', label='true gap > 0')
for i, (a, b) in enumerate(zip(z, p)):
    ax.text(a + b + 0.01, i, f'{a + b:.3f}', va='center')
ax.set_yticks(range(len(keys)), [n for _, n in keys])
ax.invert_yaxis()
ax.set_xlabel('Contribution to overall test MAE (eV), grouped protocol')
ax.set_title('B gains mostly on true-zero materials;\nwithout the classifier the error is ~3x larger')
ax.set_xlim(0, 1.25)
ax.legend(loc='center right')
ax.grid(axis='x', alpha=.3)
fig.tight_layout()
fig.savefig(out / 'error_contribution.png', dpi=150)

# 3. Method schematic (own drawing)
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis('off')
box = dict(boxstyle='round,pad=0.5', fc='#eef3fa', ec='#1f5fa8')
ax.text(.08, .5, 'Formula\n→ Magpie 132', ha='center', va='center', bbox=box)
ax.text(.38, .78, 'Classifier HGB\np = P(gap > 0)\n(all train rows)', ha='center', va='center', bbox=box)
ax.text(.38, .22, 'Regressor HGB\nr = gap | gap > 0\n(positive rows only)', ha='center', va='center', bbox=box)
ax.text(.68, .5, 'Combine (inner-CV choice)\nG1: p·r\nG2: r if p ≥ 0.5 else 0', ha='center', va='center', bbox=box)
ax.text(.92, .5, 'gap (eV)', ha='center', va='center', bbox=box)
for a, b in [((.15, .55), (.29, .75)), ((.15, .45), (.29, .25)), ((.47, .75), (.57, .55)),
             ((.47, .25), (.57, .45)), ((.79, .5), (.88, .5))]:
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->'))
ax.set_title('Hurdle model B (after Zhuo et al. 2018 SVC+SVR; XStack hurdle expert). '
             'Kept: two stages. Changed: HGB on Magpie, rule chosen on inner CV.', fontsize=11)
fig.tight_layout()
fig.savefig(out / 'method_hurdle.png', dpi=150)
print('figures written to', out)
