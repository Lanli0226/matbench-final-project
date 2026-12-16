"""Label-free correlation audit of the 132 standardized Magpie columns.

Pearson on z-scored columns (z-scoring does not change Pearson r) and Spearman on ranks.
Disclosure of redundancy between ablation groups; never reads labels.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import spec


def audit(output):
    _, x, _, _, names, parsed = spec.identity()
    output.mkdir(parents=True, exist_ok=False)
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd == 0, 1, sd)
    short = [n.replace('MagpieData ', '') for n in names]
    pearson = pd.DataFrame(np.corrcoef(z, rowvar=False), short, short)
    spearman = pd.DataFrame(z, columns=short).corr('spearman')
    constant = [short[i] for i in np.flatnonzero(sd == 0)]
    pearson.to_csv(output/'pearson.csv', float_format='%.6f')
    spearman.to_csv(output/'spearman.csv', float_format='%.6f')

    props = list(dict.fromkeys(p for _, p in parsed))
    group_of = {p: g for g, ps in spec.REMOVED.items() for p in ps}
    label = [f'{p} [{group_of.get(p, "-")}]' for p in props]
    absolute = np.fmax(pearson.abs().to_numpy(), spearman.abs().to_numpy())
    absolute = np.nan_to_num(absolute)
    index = {p: [i for i, (_, q) in enumerate(parsed) if q == p] for p in props}
    prop_max = pd.DataFrame([[absolute[np.ix_(index[a], index[b])].max() if a != b else 1.0
                              for b in props] for a in props], label, label)
    prop_max.to_csv(output/'property_max_abs_r.csv', float_format='%.4f')

    # Removed column -> strongest kept column in the same representation.
    rows = []
    for group, keep in spec.masks(parsed).items():
        drop = np.setdiff1d(np.arange(len(names)), keep)
        for i in drop:
            j = keep[np.argmax(absolute[i, keep])]
            rows.append(dict(group=group, removed=short[i], best_kept=short[j], max_abs_r=absolute[i, j],
                             pearson=pearson.iat[i, j], spearman=spearman.iat[i, j]))
    nearest = pd.DataFrame(rows)
    nearest.to_csv(output/'removed_vs_kept.csv', index=False, float_format='%.4f')

    # Property clusters on 1 - max|r|, threshold 0.9 |r|.
    distance = 1 - prop_max.to_numpy()
    np.fill_diagonal(distance, 0)
    cluster = fcluster(linkage(squareform(distance, checks=False), 'average'), t=0.1, criterion='distance')
    clusters = pd.DataFrame(dict(property=props, group=[group_of.get(p, '-') for p in props], cluster=cluster))
    clusters.sort_values(['cluster', 'group']).to_csv(output/'property_clusters_r090.csv', index=False)

    order = [i for p in props for i in index[p]]
    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(pearson.to_numpy()[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1)
    ticks = [k * 6 + 2.5 for k in range(len(props))]
    ax.set_xticks(ticks, label, rotation=90, fontsize=8)
    ax.set_yticks(ticks, label, fontsize=8)
    for k in range(1, len(props)):
        ax.axhline(k * 6 - .5, color='k', lw=.3)
        ax.axvline(k * 6 - .5, color='k', lw=.3)
    ax.set_title('Pearson r of 132 standardized Magpie columns (6 statistics per property; [ablation group])')
    fig.colorbar(im, shrink=.6, label='Pearson r')
    fig.tight_layout()
    fig.savefig(output/'pearson_heatmap.png', dpi=130)

    summary = nearest.groupby('group').max_abs_r.agg(
        removed='size', median='median', min='min',
        ge_090=lambda s: int((s >= .9).sum()), ge_095=lambda s: int((s >= .95).sum()))
    print('constant columns:', constant or 'none')
    print(summary.round(3).to_string())
    print(clusters.groupby('cluster').apply(lambda d: ', '.join(f'{p}[{g}]' for p, g in zip(d.property, d.group)),
                                            include_groups=False).to_string())
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)
