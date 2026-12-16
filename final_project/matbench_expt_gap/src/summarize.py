"""Issue #10 summary: per-fold metrics, seed/fold SD (ddof=1), paired deltas, ablations, group bootstrap."""
import json

import numpy as np
import pandas as pd

from experiment import (BOOT_N, BOOT_SEED, FOLDS, NEAR_ZERO, PROTOCOLS, SEEDS, b_pred, dump, load_inputs,
                        rows, sha)

METHODS = ('dummy_mean', 'dummy_median', 'A', 'B', 'H02', 'H02_raw', 'RF', 'CAT', 'strongest',
           'abl1_swap_rule', 'abl2_reg_all_rows', 'abl3_no_classifier', 'abl4_oracle')
DELTAS = (('B', 'A'), ('B', 'strongest'), ('B', 'H02'), ('abl1_swap_rule', 'B'), ('abl2_reg_all_rows', 'B'),
          ('abl3_no_classifier', 'B'), ('abl4_oracle', 'B'))
STATS = ('mae', 'rmse', 'mae_zero', 'mae_positive', 'mae_near_zero', 'contrib_zero', 'contrib_positive')


def unit_predictions(run, splits, y, protocol, seed, fold, sel):
    def pred(fam, cand, kind):
        d = run / 'outer' / f'{protocol}-{seed}-{fold}-outer-None-{fam}-{cand}-{kind}'
        p, r = np.load(d / 'pred.npy'), np.load(d / 'rows.npy')
        assert np.array_equal(r, test)
        return p

    train, test = rows(splits, protocol, fold, 'outer', None)
    b_cand, rule = sel['B'].split('-')
    p, r = pred('HGB', b_cand, 'clf'), pred('HGB', b_cand, 'pos')
    out = dict(
        dummy_mean=np.full(len(test), y[train].mean()), dummy_median=np.full(len(test), np.median(y[train])),
        A=np.maximum(pred('HGB', sel['A'], 'reg'), 0), B=b_pred(p, r, rule),
        H02_raw=pred('HGB', 'H02', 'reg'), RF=np.maximum(pred('RF', sel['RF'], 'reg'), 0),
        CAT=np.maximum(pred('CAT', sel['CAT'], 'reg'), 0),
        abl1_swap_rule=b_pred(p, r, 'G2' if rule == 'G1' else 'G1'),
        abl2_reg_all_rows=b_pred(p, pred('HGB', b_cand, 'reg'), rule),
        abl3_no_classifier=np.maximum(r, 0), abl4_oracle=b_pred((y[test] > 0).astype(float), r, rule))
    out['H02'] = np.maximum(out['H02_raw'], 0)
    out['strongest'] = {'A': out['A'], 'RF': out['RF'], 'CAT': out['CAT']}[sel['strongest']]
    return test, out, dict(p=p, r=r, rule=rule)


def fold_stats(err, y):
    a = np.abs(err)
    zero, pos = y == 0, y > 0
    near = pos & (y <= NEAR_ZERO)
    seg = lambda m: float(a[m].mean()) if m.any() else np.nan
    return dict(mae=float(a.mean()), rmse=float(np.sqrt(np.mean(err ** 2))), mae_zero=seg(zero),
                mae_positive=seg(pos), mae_near_zero=seg(near), contrib_zero=float(a[zero].sum() / len(a)),
                contrib_positive=float(a[pos].sum() / len(a)), n=len(a), n_zero=int(zero.sum()),
                n_positive=int(pos.sum()), n_near_zero=int(near.sum()))


def sd(x):
    return float(np.std(x, ddof=1))


def aggregate(frame):
    """frame: rows (seed, fold, value). Mean of seed means; seed SD and fold SD with ddof=1."""
    piv = frame.pivot(index='seed', columns='fold', values='value')
    return dict(mean=float(piv.mean(axis=1).mean()), seed_sd=sd(piv.mean(axis=1)), fold_sd=sd(piv.mean(axis=0)),
                n_seeds=int(piv.shape[0]), n_folds=int(piv.shape[1]))


def bootstrap(protocol, splits, y, err, rng):
    """err[(seed, fold)][method] -> abs/signed error arrays aligned with test rows. Returns per-draw stats."""
    groups = np.array(splits['groups'])
    tests = {f: np.array(splits['folds'][protocol][f]['test']) for f in FOLDS}
    if protocol == 'grouped':
        uniq = {f: sorted(set(groups[tests[f]])) for f in FOLDS}
        index = {f: {g: i for i, g in enumerate(uniq[f])} for f in FOLDS}
    else:
        allg = sorted(set(groups))
        uniq = {f: allg for f in FOLDS}
        index = {f: {g: i for i, g in enumerate(allg)} for f in FOLDS}

    # official: draw until BOOT_N draws give every fold a non-empty sample
    if protocol == 'grouped':
        counts = {f: rng.multinomial(len(uniq[f]), np.full(len(uniq[f]), 1 / len(uniq[f])), size=BOOT_N)
                  .astype(np.float64) for f in FOLDS}
        rejected = 0
    else:
        g = len(uniq[0])
        kept, rejected = [], 0
        present = [np.isin(np.arange(g), [index[f][x] for x in set(groups[tests[f]])]) for f in FOLDS]
        while sum(len(k) for k in kept) < BOOT_N:
            c = rng.multinomial(g, np.full(g, 1 / g), size=BOOT_N).astype(np.float64)
            ok = np.all([c[:, m].sum(axis=1) > 0 for m in present], axis=0)
            rejected += int((~ok).sum())
            kept.append(c[ok])
        c = np.concatenate(kept)[:BOOT_N]
        counts = {f: c for f in FOLDS}

    result, invalid = {}, {}
    for f in FOLDS:
        t = tests[f]
        gi = np.array([index[f][x] for x in groups[t]])
        G = len(uniq[f])
        yt = y[t]
        masks = dict(all=np.ones(len(t), bool), zero=yt == 0, positive=yt > 0, near=(yt > 0) & (yt <= NEAR_ZERO))
        n = {k: np.bincount(gi, weights=m.astype(float), minlength=G) for k, m in masks.items()}
        N = {k: counts[f] @ v for k, v in n.items()}
        for seed in SEEDS:
            for method, e in err[(seed, f)].items():
                a = np.abs(e)
                s = {k: np.bincount(gi, weights=a * m, minlength=G) for k, m in masks.items()}
                sq = np.bincount(gi, weights=e ** 2, minlength=G)
                S = {k: counts[f] @ v for k, v in s.items()}
                with np.errstate(invalid='ignore', divide='ignore'):
                    vals = dict(mae=S['all'] / N['all'], rmse=np.sqrt((counts[f] @ sq) / N['all']),
                                mae_zero=S['zero'] / N['zero'], mae_positive=S['positive'] / N['positive'],
                                mae_near_zero=S['near'] / N['near'], contrib_zero=S['zero'] / N['all'],
                                contrib_positive=S['positive'] / N['all'])
                for stat, v in vals.items():
                    result.setdefault((method, stat), np.zeros((len(SEEDS), len(FOLDS), BOOT_N)))
                    result[(method, stat)][SEEDS.index(seed), f] = v
    out = {k: v.mean(axis=(0, 1)) for k, v in result.items()}  # NaN draws (empty segment) stay NaN
    return out, rejected


def ci(values):
    v = values[np.isfinite(values)]
    lo, hi = np.quantile(v, [0.025, 0.975], method='linear')
    return dict(lo=float(lo), hi=float(hi), valid_draws=int(len(v)))


def verdict(c):
    if c['valid_draws'] < BOOT_N:
        return 'undetermined'
    if c['hi'] < 0:
        return 'B better'
    if c['lo'] > 0:
        return 'A better'
    return 'tie'


def summarize(run, smoke):
    X, y, splits = load_inputs(smoke)
    selection = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
    records, preds, summary = [], [], dict(selection_sha256=sha(run / 'selection.json'), smoke=smoke, protocols={})
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    for protocol in PROTOCOLS:
        err = {}
        for seed in SEEDS:
            for fold in FOLDS:
                sel = selection['units'][f'{protocol}-{seed}-{fold}']['selected']
                test, out, extra = unit_predictions(run, splits, y, protocol, seed, fold, sel)
                err[(seed, fold)] = {m: out[m] - y[test] for m in METHODS}
                for m in METHODS:
                    records.append(dict(protocol=protocol, seed=seed, fold=fold, method=m,
                                        **fold_stats(out[m] - y[test], y[test]),
                                        predicted_zero=int((out[m] == 0).sum())))
                frame = pd.DataFrame({'protocol': protocol, 'seed': seed, 'fold': fold, 'row': test,
                                      'id': [splits['ids'][i] for i in test], 'group': [splits['groups'][i] for i in test],
                                      'target': y[test], 'p': extra['p'], 'r': extra['r'], 'rule': extra['rule'],
                                      **{m: out[m] for m in METHODS}})
                preds.append(frame)
        fm = pd.DataFrame([r for r in records if r['protocol'] == protocol])
        boot, rejected = bootstrap(protocol, splits, y, err, rng)
        block = dict(methods={}, deltas={}, bootstrap_rejected_draws=rejected)
        for m in METHODS:
            block['methods'][m] = {}
            for stat in STATS:
                agg = aggregate(fm[fm.method == m][['seed', 'fold', stat]].rename(columns={stat: 'value'}))
                block['methods'][m][stat] = dict(**agg, ci95=ci(boot[(m, stat)]))
        for new, base in DELTAS:
            name = f'{new}-{base}'
            block['deltas'][name] = {}
            for stat in STATS:
                a = fm[fm.method == new].set_index(['seed', 'fold'])[stat]
                b = fm[fm.method == base].set_index(['seed', 'fold'])[stat]
                d = (a - b).rename('value').reset_index()
                agg = aggregate(d)
                c = ci(boot[(new, stat)] - boot[(base, stat)])
                block['deltas'][name][stat] = dict(**agg, ci95=c)
        block['primary'] = dict(delta='B-A', stat='mae', verdict=verdict(block['deltas']['B-A']['mae']['ci95']))
        sel_counts = {}
        for seed in SEEDS:
            for fold in FOLDS:
                for fam, c in selection['units'][f'{protocol}-{seed}-{fold}']['selected'].items():
                    sel_counts.setdefault(fam, {}).setdefault(c, 0)
                    sel_counts[fam][c] += 1
        block['selection_counts'] = sel_counts
        summary['protocols'][protocol] = block
    pd.DataFrame(records).to_csv(run / 'fold_metrics.csv', index=False)
    pd.concat(preds).to_csv(run / 'outer_predictions.csv.gz', index=False)
    summary['main_claim'] = summary['protocols']['grouped']['primary']
    dump(run / 'summary.json', summary)
    print('SUMMARY', json.dumps(summary['main_claim']), sha(run / 'summary.json'))
