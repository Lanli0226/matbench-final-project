"""Label-free audit: how well can each removed Magpie column be rebuilt from the kept ones?

Reads the feature matrix only. Disclosure of proxy strength, not a rule for choosing groups.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

import spec


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def audit(output):
    _, x, _, _, names, parsed = spec.identity()
    # ponytail: random row folds, so similar compositions can straddle folds and inflate R2
    cv = KFold(5, shuffle=True, random_state=0)
    rows = []
    for group, keep in spec.masks(parsed).items():
        drop = np.setdiff1d(np.arange(len(names)), keep)
        if not len(drop):
            continue
        kept, target = x[:, keep], x[:, drop]
        z = (kept - kept.mean(0)) / np.where(kept.std(0) == 0, 1, kept.std(0))
        linear = r2(target, cross_val_predict(LinearRegression(), z, target, cv=cv))
        tree = r2(target, cross_val_predict(
            ExtraTreesRegressor(50, max_features=0.5, random_state=0, n_jobs=4), kept, target, cv=cv))
        rows.extend(dict(group=group, feature=names[i], linear_r2=a, extra_trees_r2=b, best_r2=max(a, b))
                    for i, a, b in zip(drop, linear, tree))
    data = pd.DataFrame(rows)
    with output.open('x', encoding='utf-8', newline='') as f:
        data.to_csv(f, index=False)
    print(data.groupby('group').best_r2.agg(
        removed='size', median='median', min='min', at_least_095=lambda s: int((s >= .95).sum())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)
