"""Issue #10 experiment runner (protocol v3): inner selection, sealed outer test, summary.

Subcommands
  inner      run all inner-fold fits (resumable receipts), then write selection.json
  outer      refit selected configs on outer train folds; requires --sealed-sha of selection.json
  summarize  metrics, seed/fold SD, paired deltas, ablations and bootstrap intervals

--smoke replaces targets with random numbers and shrinks estimators; never use its output.
"""
import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import gzip
import hashlib
import json
import platform
import shutil
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
PROTOCOL = TASK / 'reports/issue10_protocol.md'
LOCK = TASK / 'environments/experiment/uv.lock'
INPUTS = {
    'downloads/matbench/matbench_expt_gap.json.gz': '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2',
    'final_project/matbench_expt_gap/runs/colab-issue10-improvement/result/splits.json':
        '7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6',
    'final_project/matbench_expt_gap/runs/colab-issue10-improvement/result/magpie/features.npz':
        '13bb6d1b0c0256e3c1412f89d191d6660522dfd2df03680bbe785b5236216d66',
}
PROTOCOL_SHA = '431bc3d2c3b26fb063b680e4e67d233b835a6ee9ec97227a495481374769b9e7'
SEEDS = (5910, 5911, 5912)
PROTOCOLS = ('grouped', 'official')
FOLDS = range(5)
HGB = {
    'H01': dict(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0),
    'H02': dict(max_iter=150, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0),
    'H03': dict(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0),
    'H04': dict(max_iter=250, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0),
}
RF = {'R01': dict(max_features=1.0, min_samples_leaf=1), 'R02': dict(max_features='sqrt', min_samples_leaf=2)}
CAT = {
    'C01': dict(depth=4, iterations=300, learning_rate=0.05), 'C02': dict(depth=6, iterations=300, learning_rate=0.05),
    'C03': dict(depth=4, iterations=600, learning_rate=0.05), 'C04': dict(depth=6, iterations=600, learning_rate=0.05),
}
RULES = ('G1', 'G2')
INNER_CAP, OUTER_CAP, HARD_CAP = 1620, 210, 1860
TIE = 1e-12
BOOT_SEED, BOOT_N = 20261205, 10_000
NEAR_ZERO = 0.5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding='utf-8')
    os.replace(tmp, path)


def load_inputs(smoke=False):
    for rel, expected in INPUTS.items():
        assert sha(ROOT / rel) == expected, f'input hash mismatch: {rel}'
    table = json.loads(gzip.decompress((ROOT / list(INPUTS)[0]).read_bytes()))
    assert table['index'] == list(range(len(table['data'])))
    y = np.array([row[1] for row in table['data']], dtype=float)
    splits = json.loads((ROOT / list(INPUTS)[1]).read_text(encoding='utf-8'))
    npz = np.load(ROOT / list(INPUTS)[2], allow_pickle=False)
    ids = [str(i) for i in npz['ids']]
    assert ids == splits['ids'] == [f'mb-expt-gap-{i:04d}' for i in range(1, 4605)]
    X = np.asarray(npz['features'], dtype=float)
    assert X.shape == (4604, 132) and np.isfinite(X).all() and len(y) == 4604 and (y >= 0).all()
    assert np.count_nonzero(y == 0) == 2450
    for protocol in PROTOCOLS:
        seen = []
        for fold in splits['folds'][protocol]:
            train, test = set(fold['train']), set(fold['test'])
            assert not train & test and len(train) + len(test) == 4604
            inner = [set(v) for v in fold['inner']]
            assert set().union(*inner) == train and sum(map(len, inner)) == len(train)
            seen += fold['test']
        assert sorted(seen) == list(range(4604))
    if smoke:
        y = np.random.default_rng(0).choice([0.0, 1.0], size=4604) * np.random.default_rng(1).gamma(2.0, 1.0, 4604)
    return X, y, splits


def estimator(family, cand, seed, kind, smoke):
    if family == 'HGB':
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        params = dict(HGB[cand], max_bins=255, early_stopping=False, random_state=seed)
        if smoke:
            params['max_iter'] = 5
        if kind == 'clf':
            return HistGradientBoostingClassifier(loss='log_loss', **params)
        return HistGradientBoostingRegressor(loss='squared_error', **params)
    if family == 'RF':
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=5 if smoke else 500, criterion='squared_error', bootstrap=True,
                                     max_depth=None, n_jobs=1, random_state=seed, **RF[cand])
    from catboost import CatBoostRegressor
    params = dict(CAT[cand])
    if smoke:
        params['iterations'] = 5
    return CatBoostRegressor(loss_function='RMSE', l2_leaf_reg=3, thread_count=1, random_seed=seed,
                             use_best_model=False, allow_writing_files=False, verbose=False, **params)


# A fit spec: (fit_id, protocol, seed, fold, stage, inner, family, cand, kind)
# kind: reg (all train rows), pos (positive rows only, B regressor), clf (B classifier gap>0)
def inner_specs():
    specs = []
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            for fold in FOLDS:
                for k in range(3):
                    base = (protocol, seed, fold, 'inner', k)
                    specs += [(*base, 'RF', c, 'reg') for c in RF]
                    specs += [(*base, 'CAT', c, 'reg') for c in CAT]
                    specs += [(*base, 'HGB', c, kind) for c in HGB for kind in ('reg', 'clf', 'pos')]
    specs = [('-'.join(map(str, s)), *s) for s in specs]
    assert len(specs) == INNER_CAP
    return specs


def rows(splits, protocol, fold, stage, inner):
    f = splits['folds'][protocol][fold]
    if stage == 'outer':
        return np.array(f['train']), np.array(f['test'])
    val = np.array(f['inner'][inner])
    train = np.array(sorted(set(f['train']) - set(f['inner'][inner])))
    return train, val


_STATE = {}


def _init(smoke):
    from threadpoolctl import threadpool_info
    _STATE['data'] = load_inputs(smoke)
    _STATE['smoke'] = smoke
    _STATE['threads'] = [dict(api=i.get('internal_api'), n=i.get('num_threads')) for i in threadpool_info()]


def run_fit(spec, outdir):
    fit_id, protocol, seed, fold, stage, inner, family, cand, kind = spec
    X, y, splits = _STATE['data']
    train, pred_rows = rows(splits, protocol, fold, stage, inner)
    if kind == 'pos':
        train = train[y[train] > 0]
    target = (y[train] > 0).astype(int) if kind == 'clf' else y[train]
    if kind == 'clf':
        assert set(np.unique(target)) == {0, 1}, 'classifier train fold misses a class'
    model = _STATE.get('make', estimator)(family, cand, seed, kind, _STATE['smoke'])
    t0 = time.time()
    model.fit(X[train], target)
    t1 = time.time()
    pred = model.predict_proba(X[pred_rows])[:, 1] if kind == 'clf' else model.predict(X[pred_rows])
    t2 = time.time()
    pred = np.asarray(pred, dtype=float)
    assert np.isfinite(pred).all() and (kind != 'clf' or ((pred >= 0) & (pred <= 1)).all())
    tmp = Path(outdir) / f'.{fit_id}.{uuid.uuid4().hex}'
    tmp.mkdir()
    np.save(tmp / 'pred.npy', pred)
    np.save(tmp / 'rows.npy', pred_rows)
    receipt = dict(fit_id=fit_id, protocol=protocol, seed=seed, fold=fold, stage=stage, inner=inner,
                   family=family, cand=cand, kind=kind, n_train=int(len(train)), n_pred=int(len(pred_rows)),
                   fit_s=round(t1 - t0, 4), predict_s=round(t2 - t1, 4), start=t0, end=t2, pid=os.getpid(),
                   threads=_STATE['threads'], pred_sha256=sha(tmp / 'pred.npy'), rows_sha256=sha(tmp / 'rows.npy'))
    dump(tmp / 'receipt.json', receipt)
    final = Path(outdir) / fit_id
    os.replace(tmp, final)
    return receipt


def verified(outdir, fit_id):
    d = Path(outdir) / fit_id
    if not (d / 'receipt.json').exists():
        return None
    r = json.loads((d / 'receipt.json').read_text(encoding='utf-8'))
    ok = r['pred_sha256'] == sha(d / 'pred.npy') and r['rows_sha256'] == sha(d / 'rows.npy')
    if not ok:
        raise SystemExit(f'receipt hash mismatch for {fit_id}; keep evidence and stop')
    return r


def execute(run, specs, sub, workers, smoke, cap, init=None, mp_context=None, serial=False):
    outdir = run / sub
    outdir.mkdir(parents=True, exist_ok=True)
    ledger = run / 'attempts.jsonl'
    attempts = [json.loads(l) for l in ledger.read_text(encoding='utf-8').splitlines()] if ledger.exists() else []
    attempts = [a for a in attempts if 'error' not in a]  # error lines annotate an attempt already counted
    todo = [s for s in specs if verified(outdir, s[0]) is None]
    order = {'RF': 0, 'CAT': 1, 'HGB': 2}
    todo.sort(key=lambda s: (order.get(s[6], 3), s[0]))
    if len(attempts) + len(todo) > cap:
        raise SystemExit(f'fit budget exceeded: {len(attempts)} attempts + {len(todo)} pending > {cap}')
    print(f'{sub}: {len(specs) - len(todo)} verified, {len(todo)} to run, workers={workers}', flush=True)
    with ledger.open('a', encoding='utf-8') as log, \
            ProcessPoolExecutor(workers, initializer=init or _init, initargs=(smoke,), mp_context=mp_context) as pool:
        if serial:  # one fit at a time: a ledger line means the fit was dispatched; stop at the first error
            for i, s in enumerate(todo, 1):
                log.write(json.dumps(dict(fit_id=s[0], stage=sub, t=time.time())) + '\n')
                log.flush()
                try:
                    r = pool.submit(run_fit, s, str(outdir)).result()
                except Exception as e:
                    log.write(json.dumps(dict(fit_id=s[0], stage=sub, t=time.time(), error=repr(e)[:500])) + '\n')
                    log.flush()
                    raise
                if i % 10 == 0 or i == len(todo):
                    print(f'{sub} {i}/{len(todo)} last={r["fit_id"]} fit_s={r["fit_s"]}', flush=True)
            todo = []
        for s in todo:
            log.write(json.dumps(dict(fit_id=s[0], stage=sub, t=time.time())) + '\n')
        log.flush()
        futures = {pool.submit(run_fit, s, str(outdir)): s for s in todo}
        done = 0
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f'{sub} {done}/{len(todo)} last={r["fit_id"]} fit_s={r["fit_s"]}', flush=True)
    for s in specs:
        assert verified(outdir, s[0]) is not None


def env_record(workers):
    import catboost, sklearn
    return dict(python=sys.version, platform=platform.platform(), node=platform.node(),
                cpu=(Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0].strip(' \t:')
                     if Path('/proc/cpuinfo').exists() else platform.processor()),
                mem_total_kb=(int(Path('/proc/meminfo').read_text().split()[1])
                              if Path('/proc/meminfo').exists() else None),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                os_cpu_count=os.cpu_count(), workers=workers,
                packages={p: version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'catboost',
                                                   'threadpoolctl')},
                protocol_sha256=sha(PROTOCOL), lock_sha256=sha(LOCK), inputs=INPUTS)


# ---------------------------------------------------------------- selection
def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def b_pred(p, r, rule):
    r = np.maximum(r, 0)
    return p * r if rule == 'G1' else np.where(p >= 0.5, r, 0.0)


def pick(scores):
    """scores: list of (name, value) in priority order; min with tie tolerance → earliest."""
    best = min(v for _, v in scores)
    return next(n for n, v in scores if v - best <= TIE)


def select(run, smoke):
    X, y, splits = load_inputs(smoke)
    out, table = {}, []
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            for fold in FOLDS:
                key = f'{protocol}-{seed}-{fold}'

                def inner_mae(fn):
                    vals = []
                    for k in range(3):
                        vals.append(fn(k))
                    return float(np.mean(vals))

                def load(k, fam, cand, kind):
                    d = run / 'inner' / f'{protocol}-{seed}-{fold}-inner-{k}-{fam}-{cand}-{kind}'
                    return np.load(d / 'pred.npy'), np.load(d / 'rows.npy')

                def direct(fam, cand):
                    def f(k):
                        pred, r = load(k, fam, cand, 'reg')
                        return mae(np.maximum(pred, 0), y[r])
                    return inner_mae(f)

                def hurdle(cand, rule):
                    def f(k):
                        p, r1 = load(k, 'HGB', cand, 'clf')
                        reg, r2 = load(k, 'HGB', cand, 'pos')
                        assert np.array_equal(r1, r2)
                        return mae(b_pred(p, reg, rule), y[r1])
                    return inner_mae(f)

                scores = {'A': [(c, direct('HGB', c)) for c in HGB],
                          'B': [(f'{c}-{g}', hurdle(c, g)) for c in HGB for g in RULES],
                          'RF': [(c, direct('RF', c)) for c in RF],
                          'CAT': [(c, direct('CAT', c)) for c in CAT]}
                sel = {fam: pick(s) for fam, s in scores.items()}
                best = {fam: dict(scores[fam])[sel[fam]] for fam in ('A', 'RF', 'CAT')}
                sel['strongest'] = pick([(fam, best[fam]) for fam in ('A', 'RF', 'CAT')])
                out[key] = dict(selected=sel, scores={f: dict(s) for f, s in scores.items()})
                for fam, s in scores.items():
                    table += [dict(unit=key, family=fam, cand=c, inner_mae=v, selected=c == sel[fam]) for c, v in s]
    manifest = dict(protocol='issue10 v3', smoke=smoke, units=out, env=env_record(None),
                    inner_receipts={p.name: sha(p / 'receipt.json') for p in sorted((run / 'inner').iterdir())
                                    if p.is_dir() and not p.name.startswith('.')})
    path = run / 'selection.json'
    if path.exists():
        raise SystemExit('selection.json already exists (sealed); refusing to overwrite')
    dump(path, manifest)
    import pandas as pd
    pd.DataFrame(table).to_csv(run / 'inner_scores.csv', index=False)
    print(f'SELECTION SHA256 {sha(path)} {path}')


def outer_specs(selection):
    specs = []
    for key, unit in selection['units'].items():
        protocol, seed, fold = key.split('-')
        base = (protocol, int(seed), int(fold), 'outer', None)
        s = unit['selected']
        b_cand = s['B'].split('-')[0]
        specs += [(*base, 'HGB', s['A'], 'reg'), (*base, 'HGB', b_cand, 'clf'), (*base, 'HGB', b_cand, 'pos'),
                  (*base, 'RF', s['RF'], 'reg'), (*base, 'CAT', s['CAT'], 'reg')]
        if s['A'] != 'H02':
            specs.append((*base, 'HGB', 'H02', 'reg'))
        if b_cand != s['A'] and b_cand != 'H02':  # ablation 2: B's params on all rows (else reuse identical fit)
            specs.append((*base, 'HGB', b_cand, 'reg'))
    specs = [('-'.join(map(str, s)), *s) for s in specs]
    assert len(specs) <= OUTER_CAP and len({s[0] for s in specs}) == len(specs)
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('inner', 'outer', 'summarize'))
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sealed-sha')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    run = a.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    flag = run / 'SMOKE'
    if a.command == 'inner' and not any(run.iterdir()):
        if a.smoke:
            flag.write_text('synthetic targets; never merge\n', encoding='utf-8')
        dump(run / 'env.json', env_record(a.workers))
    assert flag.exists() == a.smoke, 'smoke flag does not match run directory'
    if a.command == 'inner':
        assert sha(PROTOCOL) == PROTOCOL_SHA or a.smoke, 'protocol changed'
        execute(run, inner_specs(), 'inner', a.workers, a.smoke, HARD_CAP - OUTER_CAP)
        if not (run / 'selection.json').exists():
            select(run, a.smoke)
    elif a.command == 'outer':
        path = run / 'selection.json'
        if not a.sealed_sha or sha(path) != a.sealed_sha:
            raise SystemExit('selection.json SHA256 does not match --sealed-sha; outer test stays closed')
        selection = json.loads(path.read_text(encoding='utf-8'))
        execute(run, outer_specs(selection), 'outer', a.workers, a.smoke, HARD_CAP)
        print('OUTER DONE')
    else:
        from summarize import summarize
        summarize(run, a.smoke)


if __name__ == '__main__':
    main()
