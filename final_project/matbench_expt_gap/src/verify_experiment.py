"""Independent verifier for an issue #10 experiment run. Imports no training or summary code.

Checks: input hashes, receipt/file hashes, fit budget, inner selection recomputed from saved inner
predictions, outer prediction IDs equal each test fold, hurdle output rebuilt from p and r, per-fold
metrics and paired deltas against fold_metrics.csv / summary.json, and the primary bootstrap interval.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'downloads/matbench/matbench_expt_gap.json.gz'
SPLITS = ROOT / 'final_project/matbench_expt_gap/runs/colab-issue10-improvement/result/splits.json'
EXPECTED = {DATA: '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2',
            SPLITS: '7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6'}
FAMILIES = {'A': ['H01', 'H02', 'H03', 'H04'], 'RF': ['R01', 'R02'], 'CAT': ['C01', 'C02', 'C03', 'C04']}
SEEDS, FOLDS, TOL = (5910, 5911, 5912), range(5), 1e-9


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clip(x):
    return np.maximum(x, 0)


def hurdle(p, r, rule):
    return p * clip(r) if rule == 'G1' else np.where(p >= 0.5, clip(r), 0.0)


def main(run, smoke):
    for p, e in EXPECTED.items():
        assert h(p) == e, p
    assert (run / 'SMOKE').exists() == smoke
    table = json.loads(gzip.decompress(DATA.read_bytes()))
    y = np.array([r[1] for r in table['data']], float)
    if smoke:
        y = np.random.default_rng(0).choice([0.0, 1.0], size=4604) * np.random.default_rng(1).gamma(2.0, 1.0, 4604)
    splits = json.loads(SPLITS.read_text(encoding='utf-8'))
    groups = np.array(splits['groups'])

    receipts = {}
    for stage in ('inner', 'outer'):
        for d in sorted((run / stage).iterdir()):
            if d.name.startswith('.'):
                continue
            r = json.loads((d / 'receipt.json').read_text(encoding='utf-8'))
            assert r['fit_id'] == d.name and r['pred_sha256'] == h(d / 'pred.npy') and r['rows_sha256'] == h(d / 'rows.npy')
            receipts[d.name] = r
    n_inner = sum(1 for k in receipts if '-inner-' in k)
    n_outer = len(receipts) - n_inner
    attempts = len((run / 'attempts.jsonl').read_text(encoding='utf-8').splitlines())
    assert n_inner == 1620 and n_outer <= 210 and attempts <= 1860, (n_inner, n_outer, attempts)

    def load(name):
        d = run / name.split('|')[0] / name.split('|')[1]
        return np.load(d / 'pred.npy'), np.load(d / 'rows.npy')

    selection = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
    for key, unit in selection['units'].items():
        protocol, seed, fold = key.split('-')
        f = splits['folds'][protocol][int(fold)]

        def score(fam, cand, rule=None):
            vals = []
            for k in range(3):
                stem = f'inner|{key}-inner-{k}'
                if rule:
                    p, rows = load(f'{stem}-HGB-{cand}-clf')
                    r, rows2 = load(f'{stem}-HGB-{cand}-pos')
                    assert np.array_equal(rows, rows2)
                    pred = hurdle(p, r, rule)
                else:
                    pred, rows = load(f'{stem}-{"HGB" if fam == "A" else fam}-{cand}-reg')
                    pred = clip(pred)
                assert sorted(rows) == sorted(f['inner'][k])
                vals.append(np.mean(np.abs(pred - y[rows])))
            return float(np.mean(vals))

        sel = {}
        best = {}
        for fam, cands in FAMILIES.items():
            s = [(c, score(fam, c)) for c in cands]
            m = min(v for _, v in s)
            sel[fam] = next(c for c, v in s if v - m <= 1e-12)
            best[fam] = dict(s)[sel[fam]]
        s = [(f'{c}-{g}', score('B', c, g)) for c in FAMILIES['A'] for g in ('G1', 'G2')]
        m = min(v for _, v in s)
        sel['B'] = next(c for c, v in s if v - m <= 1e-12)
        m = min(best.values())
        sel['strongest'] = next(f for f in ('A', 'RF', 'CAT') if best[f] - m <= 1e-12)
        assert sel == unit['selected'], (key, sel, unit['selected'])

    fm = pd.read_csv(run / 'fold_metrics.csv')
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    assert summary['selection_sha256'] == h(run / 'selection.json')
    errs = {}
    for key, unit in selection['units'].items():
        protocol, seed, fold = key.split('-')
        test = np.array(splits['folds'][protocol][int(fold)]['test'])
        sel = unit['selected']
        stem = f'outer|{key}-outer-None'

        def get(fam, cand, kind):
            pred, rows = load(f'{stem}-{fam}-{cand}-{kind}')
            assert np.array_equal(rows, test) and np.isfinite(pred).all()
            return pred

        bc, rule = sel['B'].split('-')
        p = get('HGB', bc, 'clf')
        assert ((p >= 0) & (p <= 1)).all()
        r = get('HGB', bc, 'pos')
        train = np.array(splits['folds'][protocol][int(fold)]['train'])
        yt = y[test]
        preds = dict(A=clip(get('HGB', sel['A'], 'reg')), B=hurdle(p, r, rule),
                     RF=clip(get('RF', sel['RF'], 'reg')), CAT=clip(get('CAT', sel['CAT'], 'reg')),
                     H02=clip(get('HGB', 'H02', 'reg')), H02_raw=get('HGB', 'H02', 'reg'),
                     dummy_mean=np.full(len(test), y[train].mean()),
                     dummy_median=np.full(len(test), np.median(y[train])),
                     abl1_swap_rule=hurdle(p, r, 'G1' if rule == 'G2' else 'G2'),
                     abl2_reg_all_rows=hurdle(p, get('HGB', bc, 'reg'), rule),
                     abl3_no_classifier=clip(r), abl4_oracle=hurdle((yt > 0).astype(float), r, rule))
        preds['strongest'] = preds[sel['strongest']]
        errs[(protocol, int(seed), int(fold))] = {m: v - yt for m, v in preds.items()}
        zero, pos = yt == 0, yt > 0
        near = pos & (yt <= 0.5)
        for m, v in preds.items():
            row = fm[(fm.protocol == protocol) & (fm.seed == int(seed)) & (fm.fold == int(fold)) & (fm.method == m)]
            assert len(row) == 1, (key, m)
            a = np.abs(v - yt)
            expect = dict(mae=a.mean(), rmse=np.sqrt(np.mean((v - yt) ** 2)), mae_zero=a[zero].mean(),
                          mae_positive=a[pos].mean(), mae_near_zero=a[near].mean(),
                          contrib_zero=a[zero].sum() / len(a), contrib_positive=a[pos].sum() / len(a))
            for stat, val in expect.items():
                assert math.isclose(row[stat].iloc[0], val, abs_tol=TOL), (key, m, stat)
    n_methods = len(preds)

    for protocol in ('grouped', 'official'):
        sub = fm[fm.protocol == protocol]
        for name, block in summary['protocols'][protocol]['deltas'].items():
            new, base = name.split('-', 1)
            for stat, got in block.items():
                d = np.array([[sub[(sub.seed == s) & (sub.fold == f) & (sub.method == new)][stat].iloc[0]
                               - sub[(sub.seed == s) & (sub.fold == f) & (sub.method == base)][stat].iloc[0]
                               for f in FOLDS] for s in SEEDS])
                assert math.isclose(got['mean'], d.mean(), abs_tol=TOL), (protocol, name, stat)
                assert math.isclose(got['seed_sd'], np.std(d.mean(axis=1), ddof=1), abs_tol=TOL)
                assert math.isclose(got['fold_sd'], np.std(d.mean(axis=0), ddof=1), abs_tol=TOL)
        for m, block in summary['protocols'][protocol]['methods'].items():
            for stat, got in block.items():
                v = np.array([[sub[(sub.seed == s) & (sub.fold == f) & (sub.method == m)][stat].iloc[0]
                               for f in FOLDS] for s in SEEDS])
                assert math.isclose(got['mean'], v.mean(), abs_tol=TOL), (protocol, m, stat)
    # primary interval: grouped B-A MAE, element-set resampling within each outer fold (first draws of the stream)
    rng = np.random.Generator(np.random.PCG64(20261205))
    delta = np.zeros(10_000)
    for f in FOLDS:
        test = np.array(splits['folds']['grouped'][f]['test'])
        uniq = sorted(set(groups[test]))
        gi = np.searchsorted(uniq, groups[test])
        c = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=10_000).astype(float)
        n = c @ np.bincount(gi, minlength=len(uniq))
        for s in SEEDS:
            e = errs[('grouped', s, f)]
            delta += (c @ np.bincount(gi, np.abs(e['B']), len(uniq)) - c @ np.bincount(gi, np.abs(e['A']), len(uniq))) / n
    delta /= len(SEEDS) * len(FOLDS)
    lo, hi = np.quantile(delta, [0.025, 0.975], method='linear')
    got = summary['protocols']['grouped']['deltas']['B-A']['mae']['ci95']
    assert math.isclose(got['lo'], lo, abs_tol=TOL) and math.isclose(got['hi'], hi, abs_tol=TOL), (got, lo, hi)
    files = sorted(p for p in run.iterdir() if p.is_file())
    manifest = dict(run=run.name, verified=True, n_inner_fits=n_inner, n_outer_fits=n_outer, attempts=attempts,
                    inputs={str(k.relative_to(ROOT)).replace('\\', '/'): v for k, v in EXPECTED.items()},
                    outputs={p.name: h(p) for p in files if p.name != 'verification.json'},
                    fit_receipts=len(receipts))
    (run / 'verification.json').write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
    print(f'Verified run {run.name}: {n_inner} inner + {n_outer} outer fits ({attempts} attempts), '
          f'selection for 30 units, outer IDs, p-r rules, {n_methods} methods x 7 metrics per fold, '
          f'all method/delta means and seed/fold SD; '
          f'primary grouped B-A MAE {summary["protocols"]["grouped"]["deltas"]["B-A"]["mae"]["mean"]:+.6f} eV, '
          f'CI {summary["protocols"]["grouped"]["deltas"]["B-A"]["mae"]["ci95"]}, '
          f'verdict {summary["main_claim"]["verdict"]}')
    return errs, groups, y, splits


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    main(a.run.resolve(), a.smoke)
