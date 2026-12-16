"""Independent verifier for issue #12. Imports no runner code (experiment, robustness, robust_summary, summarize).

usage: verify_robustness.py SELECTION_JSON CPU_RUN GPU_INNER_RUN[,GPU_OUTER_RUN]|- SUMMARY_DIR
                            [--tb SELECTION_TB_JSON TB_INNER_RUN0 TB_INNER_RUN1 TB_OUTER_RUN]
Re-reads the official data and the frozen split file, recomputes every selection from inner predictions, checks
outer IDs and receipts, rebuilds all methods, per-unit metrics, deltas with split SD, the primary pooled interval
and the per-split B-A intervals, then writes verification.json.
"""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
PROTOCOL = (TASK / 'reports/robustness_tabpfn_protocol.md', '48ea249c9e57bd6d7be3415b63eb68f5fab736e1a8b062a451dc3f6b1abadefe')
SPLITS = (TASK / 'runs/robustness-splits/splits_robustness.json',
          '5ea081b50ed8c8b4f22b34e956394cdf9c8b890ae6d55b569e8ed22e383781e7')
DATA = (ROOT / 'downloads/matbench/matbench_expt_gap.json.gz',
        '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2')
WEIGHT_SHA = 'ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3'
NAMES, SEED, FOLDS = ('s5913', 's5914', 's5915'), 5910, range(5)
HGB, TPF = ('H01', 'H02', 'H03', 'H04'), ('T01', 'T02', 'T03', 'T04')
B_RULES = ('G1', 'G2@0.5')
BP_RULES = ('G2@0.5', 'G1', 'G2@0.4', 'G2@0.6', 'G2@0.3', 'G2@0.7', 'G3@0.1', 'G3@0.2')
TIE, TOL, BOOT_SEED, BOOT_N = 1e-12, 1e-9, 20261206, 10_000


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rule_pred(p, r, rule):
    r = np.clip(r, 0, None)
    if rule == 'G1':
        return p * r
    kind, v = rule.split('@')
    v = float(v)
    if kind == 'G2':
        return np.where(p >= v, r, 0.0)
    out = p * r
    out[p >= 0.5 + v] = r[p >= 0.5 + v]
    out[p <= 0.5 - v] = 0.0
    return out


def first_min(items):
    best = min(v for _, v in items)
    return [n for n, v in items if v - best <= TIE][0]


def fit(run, name, fold, stage, inner, fam, cand, kind):
    d = run / stage / f'{name}-{SEED}-{fold}-{stage}-{inner}-{fam}-{cand}-{kind}'
    rec = json.loads((d / 'receipt.json').read_text(encoding='utf-8'))
    assert rec['pred_sha256'] == h(d / 'pred.npy') and rec['rows_sha256'] == h(d / 'rows.npy'), d.name
    return np.load(d / 'pred.npy'), np.load(d / 'rows.npy')


def tpf_env_ok(run):
    env = json.loads((run / 'env.json').read_text(encoding='utf-8'))
    return env['tabpfn_weight']['sha256'] == WEIGHT_SHA and 'T4' in env['gpu']


def attempts(run):
    return sum(1 for line in (run / 'attempts.jsonl').read_text(encoding='utf-8').splitlines()
               if 'error' not in json.loads(line))


def main(sel_path, cpu, gpu, sdir, gpu_out=None, tb=None):
    for path, digest in (PROTOCOL, SPLITS, DATA):
        assert h(path) == digest, path
    table = json.loads(gzip.decompress(DATA[0].read_bytes()))
    y = np.array([row[1] for row in table['data']], dtype=float)
    splits = json.loads(SPLITS[0].read_text(encoding='utf-8'))
    groups = np.array(splits['groups'])
    sel_all = json.loads(sel_path.read_text(encoding='utf-8'))
    smoke = sel_all['smoke']
    assert sel_all['splits_sha256'] == SPLITS[1] and sel_all['protocol_sha256'] == PROTOCOL[1]
    if smoke:  # pipeline test only: same synthetic targets as the runner's --smoke
        y = np.random.default_rng(0).choice([0.0, 1.0], size=len(y)) * np.random.default_rng(1).gamma(2.0, 1.0, len(y))
    t_ok = sel_all['t_complete']
    assert t_ok == (gpu is not None)
    gpu_out = gpu_out or gpu
    if t_ok and not smoke:
        assert tpf_env_ok(gpu) and tpf_env_ok(gpu_out)
    count = lambda run: sum(1 for d in (run / 'inner').iterdir() if d.is_dir() and not d.name.startswith('.'))
    n_inner = {'cpu': count(cpu), 'gpu': count(gpu) if gpu else 0}
    assert smoke or attempts(cpu) <= 645
    assert smoke or gpu is None or attempts(gpu) + (attempts(gpu_out) if gpu_out != gpu else 0) <= 210
    assert n_inner['cpu'] == 540 and n_inner['gpu'] == (180 if t_ok else 0), n_inner
    if tb:  # TB extension: two inner shards (<= 187 ledger lines each) and one outer run, hard cap 405
        tb_sel_path, tb_inner, tb_out = tb
        tb_sel = json.loads(tb_sel_path.read_text(encoding='utf-8'))
        assert tb_sel['splits_sha256'] == SPLITS[1] and tb_sel['protocol_sha256'] == PROTOCOL[1] and tb_sel['smoke'] == smoke
        assert smoke or all(tpf_env_ok(r) for r in (*tb_inner, tb_out))
        assert smoke or (all(attempts(r) <= 187 for r in tb_inner) and sum(map(attempts, (*tb_inner, tb_out))) <= 405)
        n_inner['tb'] = sum(map(count, tb_inner))
        assert n_inner['tb'] == 360, n_inner
        tb_where = {d.name: r for r in tb_inner for d in (r / 'inner').iterdir() if d.is_dir()}

    errs, metrics = {}, []
    for name in NAMES:
        for fold in FOLDS:
            f = splits['folds'][name][fold]
            train, test = np.array(f['train']), np.array(f['test'])
            assert not set(train) & set(test) and not set(groups[train]) & set(groups[test])
            # selection from inner predictions
            def inner_mae(fn):
                vals = []
                for k in range(3):
                    va = np.array(f['inner'][k])
                    pred, rows = fn(k)
                    assert np.array_equal(np.sort(rows), np.sort(va))
                    vals.append(np.mean(np.abs(pred - y[rows])))
                return float(np.mean(vals))

            def direct(run, fam, c):
                return inner_mae(lambda k: (lambda pr: (np.clip(pr[0], 0, None), pr[1]))(
                    fit(run, name, fold, 'inner', k, fam, c, 'reg')))

            def hurdle(c, rule, fam='HGB'):
                def one(k):
                    if fam == 'TPF':
                        run = tb_where[f'{name}-{SEED}-{fold}-inner-{k}-TPF-{c}-clf']
                        assert run is tb_where[f'{name}-{SEED}-{fold}-inner-{k}-TPF-{c}-pos']
                    else:
                        run = cpu
                    p, r1 = fit(run, name, fold, 'inner', k, fam, c, 'clf')
                    r, r2 = fit(run, name, fold, 'inner', k, fam, c, 'pos')
                    assert np.array_equal(r1, r2) and ((p >= 0) & (p <= 1)).all()
                    return rule_pred(p, r, rule), r1
                return inner_mae(one)

            a = first_min([(c, direct(cpu, 'HGB', c)) for c in HGB])
            b_scores = [(f'{c}-{g}', hurdle(c, g)) for c in HGB for g in B_RULES]
            b = first_min(b_scores)
            b_row, b_rule = b.split('-')
            bp = first_min([(f'{b_row}-{g}', hurdle(b_row, g)) for g in BP_RULES])
            mine = dict(A=a, B=b, Bp=bp)
            if t_ok:
                t_scores = [(c, direct(gpu, 'TPF', c)) for c in TPF]
                mine['T'] = first_min(t_scores)
                a_val = direct(cpu, 'HGB', a)
                mine['S'] = first_min([('A', a_val), ('T', dict(t_scores)[mine['T']])])
            assert mine == sel_all['units'][f'{name}-{fold}']['selected'], (name, fold, mine)
            if tb:
                tb_pick = first_min([(f'{c}-{g}', hurdle(c, g, 'TPF')) for c in TPF for g in B_RULES])
                assert tb_pick == tb_sel['units'][f'{name}-{fold}']['selected']['TB'], (name, fold, tb_pick)
            # outer predictions
            def outer(run, fam, c, kind):
                pred, rows = fit(run, name, fold, 'outer', None, fam, c, kind)
                assert np.array_equal(rows, test) and np.isfinite(pred).all()
                return pred
            p, r = outer(cpu, 'HGB', b_row, 'clf'), outer(cpu, 'HGB', b_row, 'pos')
            assert ((p >= 0) & (p <= 1)).all()
            swap = {'G1': 'G2@0.5', 'G2@0.5': 'G1'}[b_rule]
            preds = dict(dummy_median=np.full(len(test), np.median(y[train])),
                         A=np.clip(outer(cpu, 'HGB', a, 'reg'), 0, None), B=rule_pred(p, r, b_rule),
                         Bp=rule_pred(p, r, bp.split('-')[1]),
                         R01=np.clip(outer(cpu, 'RF', 'R01', 'reg'), 0, None),
                         C04=np.clip(outer(cpu, 'CAT', 'C04', 'reg'), 0, None),
                         abl1_swap_rule=rule_pred(p, r, swap),
                         abl2_reg_all_rows=rule_pred(p, outer(cpu, 'HGB', b_row, 'reg'), b_rule),
                         abl3_no_classifier=np.clip(r, 0, None),
                         abl4_oracle=rule_pred((y[test] > 0).astype(float), r, b_rule))
            if t_ok:
                preds['T'] = np.clip(outer(gpu_out, 'TPF', mine['T'], 'reg'), 0, None)
                preds['S'] = preds[mine['S']]
            if tb:
                row, rule = tb_pick.split('-')
                ptb = outer(tb_out, 'TPF', row, 'clf')
                assert ((ptb >= 0) & (ptb <= 1)).all()
                preds['TB'] = rule_pred(ptb, outer(tb_out, 'TPF', row, 'pos'), rule)
            yt = y[test]
            errs[(name, fold)] = {m: v - yt for m, v in preds.items()}
            for m, v in preds.items():
                e = np.abs(v - yt)
                metrics.append(dict(split=name, fold=fold, method=m, mae=e.mean(), rmse=np.sqrt(np.mean((v - yt) ** 2)),
                                    mae_zero=e[yt == 0].mean(), mae_positive=e[yt > 0].mean(),
                                    contrib_zero=e[yt == 0].sum() / len(e), contrib_positive=e[yt > 0].sum() / len(e)))
    mine_fm = pd.DataFrame(metrics).set_index(['split', 'fold', 'method'])
    fm = pd.read_csv(sdir / 'unit_metrics.csv').set_index(['split', 'fold', 'method'])
    assert set(mine_fm.index) == set(fm.index)
    for col in mine_fm.columns:
        assert np.allclose(mine_fm[col], fm.loc[mine_fm.index, col], atol=TOL, rtol=0), col
    summary = json.loads((sdir / 'summary.json').read_text(encoding='utf-8'))
    assert summary['selection_sha256'] == h(sel_path)
    assert summary.get('tb_selection_sha256') == (h(tb[0]) if tb else None)

    def split_means(new, base):
        d = mine_fm['mae'].xs(new, level='method') - (mine_fm['mae'].xs(base, level='method') if base else 0)
        return np.array([d.xs(n, level='split').mean() for n in NAMES])

    for name, block in summary['deltas'].items():
        new, base = name.split('-', 1)
        m = split_means(new, base)
        assert math.isclose(block['mae']['mean'], m.mean(), abs_tol=TOL), name
        assert math.isclose(block['mae']['split_sd'], np.std(m, ddof=1), abs_tol=TOL), name

    # bootstrap (independent re-implementation of the frozen rules)
    uniq = np.array(sorted(set(groups)))
    gidx = np.searchsorted(uniq, groups)
    G = len(uniq)
    seq = np.random.SeedSequence(BOOT_SEED).spawn(1 + len(NAMES))
    rng = np.random.Generator(np.random.PCG64(seq[0]))
    tests = {k: gidx[np.array(splits['folds'][k[0]][k[1]]['test'])] for k in errs}
    kept = []
    while sum(map(len, kept)) < BOOT_N:
        c = rng.multinomial(G, np.full(G, 1 / G), size=BOOT_N).astype(float)
        ok = np.ones(BOOT_N, bool)
        for gi in tests.values():
            ok &= c[:, np.unique(gi)].sum(axis=1) > 0
        kept.append(c[ok])
    c = np.concatenate(kept)[:BOOT_N]
    primary = ('B', 'S') if t_ok else ('B', 'A')
    d = np.zeros(BOOT_N)
    for k, gi in tests.items():
        n = c @ np.bincount(gi, minlength=G)
        d += (c @ np.bincount(gi, np.abs(errs[k][primary[0]]), G) - c @ np.bincount(gi, np.abs(errs[k][primary[1]]), G)) / n
    lo, hi = np.quantile(d / len(tests), [0.025, 0.975], method='linear')
    got = summary['deltas']['-'.join(primary)]['mae']['ci95_pooled']
    assert math.isclose(got['lo'], lo, abs_tol=TOL) and math.isclose(got['hi'], hi, abs_tol=TOL), (got, lo, hi)
    for i, name in enumerate(NAMES):
        srng = np.random.Generator(np.random.PCG64(seq[1 + i]))
        dd = np.zeros(BOOT_N)
        for fold in FOLDS:
            gi = tests[(name, fold)]
            u = np.unique(gi)
            loc = np.searchsorted(u, gi)
            cc = srng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT_N).astype(float)
            n = cc @ np.bincount(loc, minlength=len(u))
            e = errs[(name, fold)]
            dd += (cc @ np.bincount(loc, np.abs(e['B']), len(u)) - cc @ np.bincount(loc, np.abs(e['A']), len(u))) / n
        lo, hi = np.quantile(dd / len(FOLDS), [0.025, 0.975], method='linear')
        got = summary['deltas']['B-A']['mae']['per_split'][name]['ci95']
        assert math.isclose(got['lo'], lo, abs_tol=TOL) and math.isclose(got['hi'], hi, abs_tol=TOL), (name, got, lo, hi)

    record = dict(verified=True, selection_sha256=h(sel_path), tb_selection_sha256=h(tb[0]) if tb else None,
                  t_complete=t_ok, inner_fits=n_inner, deltas_checked=sorted(summary['deltas']),
                  primary='-'.join(primary), primary_ci95=summary['deltas']['-'.join(primary)]['mae']['ci95_pooled'],
                  outputs={p.name: h(p) for p in sorted(sdir.iterdir()) if p.is_file() and p.name != 'verification.json'})
    (sdir / 'verification.json').write_text(json.dumps(record, indent=1, sort_keys=True), encoding='utf-8')
    print('SMOKE (synthetic targets) ' * smoke + f"Verified issue 12: {n_inner} inner fits, 15 selections, outer IDs, {len(preds)} methods, deltas, "
          f"pooled {record['primary']} CI {record['primary_ci95']} and per-split B-A CIs")


if __name__ == '__main__':
    argv = sys.argv[1:]
    tb = None
    if '--tb' in argv:
        i = argv.index('--tb')
        tb, argv = (Path(argv[i + 1]), tuple(Path(a) for a in argv[i + 2:i + 4]), Path(argv[i + 4])), argv[:i] + argv[i + 5:]
    sel, cpu, gpu, sdir = argv
    gpu_in, _, gpu_out = gpu.partition(',')
    main(Path(sel), Path(cpu), None if gpu == '-' else Path(gpu_in), Path(sdir), Path(gpu_out) if gpu_out else None, tb)
