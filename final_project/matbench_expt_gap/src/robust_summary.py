"""Issue #12 summary (Windows only): per-unit metrics, split/fold SD, pooled and per-split element-set bootstrap.

usage: robust_summary.py SELECTION_JSON CPU_RUN [GPU_OUTER_RUN] OUT_DIR [--tb SELECTION_TB_JSON TB_OUTER_RUN]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import dump, sha
from robustness import FOLDS, NAMES, SEED, SPLITS, gate, load
from summarize import fold_stats

BOOT_SEED, BOOT_N = 20261206, 10_000
STATS = ('mae', 'rmse', 'mae_zero', 'mae_positive', 'mae_near_zero', 'contrib_zero', 'contrib_positive')
SWAP = {'G1': 'G2@0.5', 'G2@0.5': 'G1'}


def unit_predictions(cpu, gpu, y, train, test, name, fold, sel, tb=None):
    def pred(run, fam, cand, kind):
        d = run / 'outer' / f'{name}-{SEED}-{fold}-outer-None-{fam}-{cand}-{kind}'
        p, r = np.load(d / 'pred.npy'), np.load(d / 'rows.npy')
        assert np.array_equal(r, test), d.name
        return p

    b_row, rule = sel['B'].split('-')
    bp_rule = sel['Bp'].split('-')[1]
    p, r = pred(cpu, 'HGB', b_row, 'clf'), pred(cpu, 'HGB', b_row, 'pos')
    out = dict(dummy_median=np.full(len(test), np.median(y[train])),
               A=np.maximum(pred(cpu, 'HGB', sel['A'], 'reg'), 0), B=gate(p, r, rule), Bp=gate(p, r, bp_rule),
               R01=np.maximum(pred(cpu, 'RF', 'R01', 'reg'), 0), C04=np.maximum(pred(cpu, 'CAT', 'C04', 'reg'), 0),
               abl1_swap_rule=gate(p, r, SWAP[rule]),
               abl2_reg_all_rows=gate(p, pred(cpu, 'HGB', b_row, 'reg'), rule),
               abl3_no_classifier=np.maximum(r, 0), abl4_oracle=gate((y[test] > 0).astype(float), r, rule))
    if 'T' in sel:
        out['T'] = np.maximum(pred(gpu, 'TPF', sel['T'], 'reg'), 0)
        out['S'] = out[sel['S']]
    if tb is not None:  # TB extension: (outer run, 'row-rule') from selection_tb.json
        run, (row, tb_rule) = tb[0], tb[1].split('-')
        out['TB'] = gate(pred(run, 'TPF', row, 'clf'), pred(run, 'TPF', row, 'pos'), tb_rule)
    return out, p, r


def boot_matrix(rng, sizes):
    return rng.multinomial(sizes, np.full(sizes, 1 / sizes), size=BOOT_N).astype(np.float64)


def main(selection_path, cpu, gpu, out, tb=None):
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    tb_sel = tb and json.loads(tb[0].read_text(encoding='utf-8'))
    assert tb_sel is None or (tb_sel['splits_sha256'] == sha(SPLITS) and tb_sel['smoke'] == selection['smoke'])
    _, y, splits = load(selection['smoke'])
    assert selection['splits_sha256'] == sha(SPLITS)
    t_ok = selection['t_complete']
    groups = np.array(splits['groups'])
    uniq = np.array(sorted(set(groups)))
    gidx = np.searchsorted(uniq, groups)
    records, frames, err = [], [], {}
    for name in NAMES:
        for fold in FOLDS:
            f = splits['folds'][name][fold]
            train, test = np.array(f['train']), np.array(f['test'])
            sel = selection['units'][f'{name}-{fold}']['selected']
            unit_tb = tb and (tb[1], tb_sel['units'][f'{name}-{fold}']['selected']['TB'])
            preds, p, r = unit_predictions(cpu, gpu, y, train, test, name, fold, sel, unit_tb)
            err[(name, fold)] = {m: v - y[test] for m, v in preds.items()}
            for m, v in preds.items():
                records.append(dict(split=name, fold=fold, method=m, **fold_stats(v - y[test], y[test])))
            frames.append(pd.DataFrame(dict(split=name, fold=fold, row=test, id=[splits['ids'][i] for i in test],
                                            group=groups[test], target=y[test], p=p, r=r, **preds)))
    fm = pd.DataFrame(records)
    methods = list(err[(NAMES[0], 0)])

    def agg(values):  # values[(name, fold)] -> scalar
        per_split = np.array([np.mean([values[(n, f)] for f in FOLDS]) for n in NAMES])
        return dict(mean=float(per_split.mean()), split_sd=float(np.std(per_split, ddof=1)),
                    per_split={n: dict(mean=float(m), fold_sd=float(np.std([values[(n, f)] for f in FOLDS], ddof=1)))
                               for n, m in zip(NAMES, per_split)})

    def stat_table(method):
        sub = fm[fm.method == method].set_index(['split', 'fold'])
        return {s: {k: float(v) for k, v in sub[s].items()} for s in STATS}

    seq = np.random.SeedSequence(BOOT_SEED).spawn(1 + len(NAMES))
    # pooled: one draw over all element sets, the same weight in every split's test fold
    rng = np.random.Generator(np.random.PCG64(seq[0]))
    G = len(uniq)
    kept, rejected = [], 0
    unit_groups = {(n, f): np.unique(gidx[np.array(splits['folds'][n][f]['test'])]) for n in NAMES for f in FOLDS}
    while sum(len(k) for k in kept) < BOOT_N:
        c = boot_matrix(rng, G)
        ok = np.all([c[:, g].sum(axis=1) > 0 for g in unit_groups.values()], axis=0)
        rejected += int((~ok).sum())
        kept.append(c[ok])
    pooled_counts = np.concatenate(kept)[:BOOT_N]

    def pooled_draws(method):
        acc = np.zeros(BOOT_N)
        for (n, f), e in err.items():
            gi = gidx[np.array(splits['folds'][n][f]['test'])]
            acc += (pooled_counts @ np.bincount(gi, np.abs(e[method]), G)) / (pooled_counts @ np.bincount(gi, None, G))
        return acc / len(err)

    split_draws = {}
    for i, n in enumerate(NAMES):
        srng = np.random.Generator(np.random.PCG64(seq[1 + i]))
        draws = {m: np.zeros(BOOT_N) for m in methods}
        for f in FOLDS:
            t = np.array(splits['folds'][n][f]['test'])
            u = np.unique(gidx[t])
            local = np.searchsorted(u, gidx[t])
            c = boot_matrix(srng, len(u))
            cnt = c @ np.bincount(local, None, len(u))
            for m in methods:
                draws[m] += (c @ np.bincount(local, np.abs(err[(n, f)][m]), len(u))) / cnt
        split_draws[n] = {m: v / len(FOLDS) for m, v in draws.items()}

    def ci(v):
        lo, hi = np.quantile(v, [0.025, 0.975], method='linear')
        return dict(lo=float(lo), hi=float(hi))

    def verdict(c):
        return 'new better' if c['hi'] < 0 else 'base better' if c['lo'] > 0 else 'tie'

    pooled = {m: pooled_draws(m) for m in methods}
    summary = dict(selection_sha256=sha(selection_path), tb_selection_sha256=tb and sha(tb[0]), t_complete=t_ok, boot_seed=BOOT_SEED,
                   boot=dict(n=BOOT_N, pooled_rejected=rejected,
                             streams='SeedSequence(20261206).spawn(4): [0] pooled, [1..3] splits in order'),
                   methods={}, deltas={})
    for m in methods:
        tab = stat_table(m)
        summary['methods'][m] = {s: agg(tab[s]) for s in STATS}
        summary['methods'][m]['mae']['ci95_pooled'] = ci(pooled[m])
        for n in NAMES:
            summary['methods'][m]['mae']['per_split'][n]['ci95'] = ci(split_draws[n][m])
    pairs = [('B', 'A'), ('Bp', 'B'), ('abl1_swap_rule', 'B'), ('abl2_reg_all_rows', 'B'),
             ('abl3_no_classifier', 'B'), ('abl4_oracle', 'B')]
    if t_ok:
        pairs = [('B', 'S'), ('B', 'T'), ('T', 'A')] + pairs
    if tb:  # secondary (protocol): TB against T and B
        pairs += [('TB', 'T')] * t_ok + [('TB', 'B')]
    for new, base in pairs:
        a, b = stat_table(new), stat_table(base)
        block = {s: agg({k: a[s][k] - b[s][k] for k in a[s]}) for s in STATS}
        block['mae']['ci95_pooled'] = c = ci(pooled[new] - pooled[base])
        block['mae']['verdict_pooled'] = verdict(c)
        for n in NAMES:
            cs = ci(split_draws[n][new] - split_draws[n][base])
            block['mae']['per_split'][n].update(ci95=cs, verdict=verdict(cs))
        summary['deltas'][f'{new}-{base}'] = block
    ba = summary['deltas']['B-A']['mae']['per_split']
    summary['primary'] = (dict(delta='B-S', verdict=summary['deltas']['B-S']['mae']['verdict_pooled']) if t_ok
                          else dict(delta='B-S', verdict='undetermined (T missing)'))
    summary['stability_B_vs_A'] = 'stable' if all(v['ci95']['hi'] < 0 for v in ba.values()) else 'not stable'
    summary['Bp_adoption'] = summary['deltas']['Bp-B']['mae']['verdict_pooled']
    summary['selection_counts'] = {fam: pd.Series([u['selected'][fam] for u in selection['units'].values()])
                                   .value_counts().to_dict() for fam in selection['units'][f'{NAMES[0]}-0']['selected']}
    if tb:
        summary['selection_counts']['TB'] = pd.Series([u['selected']['TB'] for u in tb_sel['units'].values()]
                                                      ).value_counts().to_dict()
    out.mkdir(parents=True, exist_ok=True)
    fm.to_csv(out / 'unit_metrics.csv', index=False)
    pd.concat(frames).to_csv(out / 'outer_predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    dump(out / 'summary.json', summary)
    print('PRIMARY', json.dumps(summary['primary']), 'STABILITY', summary['stability_B_vs_A'],
          'Bp', summary['Bp_adoption'], sha(out / 'summary.json'))


if __name__ == '__main__':
    argv = sys.argv[1:]
    tb = None
    if '--tb' in argv:
        i = argv.index('--tb')
        tb, argv = (Path(argv[i + 1]), Path(argv[i + 2]).resolve()), argv[:i] + argv[i + 3:]
    sel, cpu, *rest = map(Path, argv)
    gpu, out = (rest[0], rest[1]) if len(rest) == 2 else (None, rest[0])
    main(sel, cpu.resolve(), gpu.resolve() if gpu else None, out, tb)
