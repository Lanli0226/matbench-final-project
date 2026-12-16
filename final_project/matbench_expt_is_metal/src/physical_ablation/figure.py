"""Table 2 figure: paired ΔBA (pp) of each removed group versus the same model's Full, zero-based."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {'B': 'B Electronegativity', 'C': 'C Valence', 'D': 'D Unfilled',
          'E': 'E Periodic position', 'F': 'F Size/volume'}
STYLE = {'rf': ('RF', '#4C72B0', -0.15), 'tabpfn': ('TabPFN', '#DD8452', 0.15)}


def draw(run):
    table = pd.read_csv(run/'table2.csv')
    table = table[table.group != 'A']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, protocol in zip(axes, ('official', 'grouped')):
        for model, (name, color, shift) in STYLE.items():
            rows = table[(table.protocol == protocol) & (table.model == model)].set_index('group').loc[list(LABELS)]
            x = [i + shift for i in range(len(LABELS))]
            ax.errorbar(x, rows.ba_delta_mean, yerr=rows.ba_delta_seed_sd, fmt='o', color=color, capsize=4,
                        label=f'{name} (bar: seed SD)')
            ax.errorbar(x, rows.ba_delta_mean, yerr=rows.ba_delta_fold_sd, fmt='none', ecolor=color,
                        alpha=.35, elinewidth=6, label=f'{name} (band: fold SD)')
        ax.axhline(0, color='k', lw=.8)
        ax.set_xticks(range(len(LABELS)), list(LABELS.values()), rotation=20, ha='right')
        ax.set_title(f'{protocol} 5-fold, 3 seeds')
        ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('ΔBA vs Full A (percentage points)')
    axes[1].legend(fontsize=8, loc='lower right')
    fig.suptitle('Feature-group removal: paired ΔBA, mean ± SD (ddof=1)')
    fig.tight_layout()
    fig.savefig(run/'delta_ba.png', dpi=150)
    print('Wrote', run/'delta_ba.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    draw(parser.parse_args().output)
