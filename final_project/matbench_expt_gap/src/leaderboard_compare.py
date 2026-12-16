"""Issue #10/#12: paired comparison with the Matbench expt_gap leaderboard on the official five folds.

usage: leaderboard_compare.py ISSUE10_RUN BENCHMARKS_DIR OUT_DIR
Leaderboard per-row predictions come from each benchmarks/<entry>/results.json.gz. Our official-protocol
predictions come from ISSUE10_RUN/outer_predictions.csv.gz. Element-set bootstrap reuses summarize.bootstrap.
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiment import BOOT_SEED, FOLDS, SEEDS, load_inputs
from summarize import bootstrap, ci

OURS = {'A': 'A: direct HGB (#10)', 'B': 'B: hurdle HGB (#10)'}
TASK = 'matbench_expt_gap'


def main(run, bench, out, tabpfn=None):
    out.mkdir(parents=True, exist_ok=True)
    _, y, splits = load_inputs()
    ids = splits['ids']
    tests = {f: splits['folds']['official'][f]['test'] for f in FOLDS}
    pred = pd.read_csv(run / 'outer_predictions.csv.gz')
    pred = pred[pred.protocol == 'official']
    ours = OURS
    if tabpfn is not None:
        ours = {'B': OURS['B'], 'T': 'T: direct TabPFN (#14)', 'TB': 'TB: hurdle TabPFN (#14)'}
        extra = pd.read_csv(tabpfn)
        assert not extra.duplicated(['fold', 'row']).any() and len(extra) == len(ids)
        assert (extra['id'] == extra['row'].map(dict(enumerate(ids)))).all()
        pred = pred.merge(extra[['fold', 'row', 'T', 'TB']], on=['fold', 'row'], validate='many_to_one')
        assert len(pred) == len(SEEDS) * len(ids)
        assert (pred.groupby(['fold', 'row'])['B'].nunique() == 1).all()

    board, files = {}, {}
    for d in sorted(bench.iterdir()):
        f = d / 'results.json.gz'
        if not f.exists():
            continue
        task = json.loads(gzip.decompress(f.read_bytes()))['tasks'].get(TASK)
        if not task:
            continue
        name = d.name.removeprefix('matbench_v0.1_')
        files[name] = hashlib.sha256(f.read_bytes()).hexdigest()
        board[name] = {}
        for fold in FOLDS:
            data = task['results'][f'fold_{fold}']['data']
            assert sorted(data) == sorted(ids[i] for i in tests[fold]), (name, fold)  # same official test rows
            board[name][fold] = np.array([data[ids[i]] for i in tests[fold]], dtype=float)

    err = {}
    for seed in SEEDS:
        for fold in FOLDS:
            t = tests[fold]
            p = pred[(pred.seed == seed) & (pred.fold == fold)].set_index('row').loc[t]
            e = {k: p[k].to_numpy() - y[t] for k in (*ours, 'dummy_mean')}
            e.update({f'lb:{n}': board[n][fold] - y[t] for n in board})
            err[(seed, fold)] = e
    boot, rejected = bootstrap('official', splits, y, err, np.random.default_rng(BOOT_SEED))

    def fold_mae(key):
        return np.array([np.mean([np.abs(err[(s, f)][key]).mean() for s in SEEDS]) for f in FOLDS])

    # sanity: our mean-of-training-fold Dummy equals the leaderboard Dummy on every fold
    assert np.allclose(fold_mae('dummy_mean'), fold_mae('lb:dummy'), atol=1e-9)

    rows = []
    for key in [f'lb:{n}' for n in board] + list(ours):
        fm = fold_mae(key)
        row = dict(entry=key.removeprefix('lb:'), ours=key in ours, mae=float(fm.mean()),
                   fold_sd=float(fm.std(ddof=1)), ci95=ci(boot[(key, 'mae')]))
        if tabpfn is not None:
            row['fold_mae'] = fm.tolist()
        for o in ours:
            if key != o:
                c = ci(boot[(o, 'mae')] - boot[(key, 'mae')])
                verdict = 'ours better' if c['hi'] < 0 else 'leaderboard better' if c['lo'] > 0 else 'tie'
                row[f'{o}_minus'] = dict(mae=float(fold_mae(o).mean() - fm.mean()),
                                         fold_sd=float((fold_mae(o) - fm).std(ddof=1)), ci95=c, verdict=verdict)
        rows.append(row)
    rows.sort(key=lambda r: r['mae'])
    for rank, r in enumerate(rows, 1):
        r['rank_with_ours'] = rank
    record = dict(task=TASK, folds='official KFold(5, shuffle, 18012019); test rows asserted identical',
                  bootstrap_rejected_draws=rejected, results_sha256=files, entries=rows)
    (out / 'leaderboard_compare.json').write_text(json.dumps(record, indent=1), encoding='utf-8')

    fig, ax = plt.subplots(figsize=(10, 6.5))
    show = [r for r in rows if r['entry'] != 'dummy']
    for i, r in enumerate(show):
        c = r['ci95']
        color = '#c0392b' if r['ours'] else '#555555'
        ax.errorbar(r['mae'], i, xerr=[[r['mae'] - c['lo']], [c['hi'] - r['mae']]], fmt='o', color=color, capsize=3)
    ax.set_yticks(range(len(show)), [ours.get(r['entry'], r['entry']) for r in show])
    for t, r in zip(ax.get_yticklabels(), show):
        t.set_color('#c0392b' if r['ours'] else 'black')
    ax.invert_yaxis()
    ax.set_xlabel('MAE on the official Matbench test folds (eV), mean of 5 folds; bars = element-set bootstrap 95% CI')
    if tabpfn is None:
        ax.set_title('Official folds: hurdle B (0.357 eV) would rank 8th of 15 and ties entries ranked 5-11;\n'
                     'the top four are better beyond the 95% CI (Dummy 1.144 eV not shown)')
    else:
        ax.set_title('TabPFN on the official folds previously used in #10 (reference ranking)')
    ax.grid(axis='x', alpha=.3)
    fig.tight_layout()
    fig.savefig(out / 'leaderboard_official.png', dpi=150)
    for r in rows:
        d = r.get('B_minus')
        print(f"{r['rank_with_ours']:2d} {r['entry']:28s} {r['mae']:.4f} sd {r['fold_sd']:.4f}",
              '' if not d else f"B-entry {d['mae']:+.4f} [{d['ci95']['lo']:+.4f}, {d['ci95']['hi']:+.4f}] {d['verdict']}")


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
