"""Robustness of the expt_gap hurdle on three new grouped splits, B' gate rules and TabPFN (T) baseline.

Reuses experiment.py for fitting, receipts, ledgers and budgets. Spec: reports/robustness_tabpfn_protocol.md.
Commands: splits | pilot | inner --host cpu|gpu|tb [--shard 0|1] | select | select-tb | outer --host cpu|gpu|tb.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import experiment as ex
from experiment import HGB, dump, mae, pick, sha

TASK, ROOT = ex.TASK, ex.ROOT
PROTOCOL = TASK / 'reports/robustness_tabpfn_protocol.md'
PROTOCOL_SHA = '48ea249c9e57bd6d7be3415b63eb68f5fab736e1a8b062a451dc3f6b1abadefe'
SPLITS = TASK / 'runs/robustness-splits/splits_robustness.json'
SPLITS_SHA = '5ea081b50ed8c8b4f22b34e956394cdf9c8b890ae6d55b569e8ed22e383781e7'
LOCKS = {'cpu': TASK / 'environments/experiment/uv.lock', 'gpu': TASK / 'environments/tabpfn/uv.lock'}
LOCKS['tb'] = LOCKS['gpu']
SPLIT_SEEDS = (5913, 5914, 5915)
NAMES = tuple(f's{s}' for s in SPLIT_SEEDS)
SEED, FOLDS = 5910, range(5)
TPF = {'T01': 4, 'T02': 8, 'T03': 16, 'T04': 32}
WEIGHT, WEIGHT_SHA = 'tabpfn-v3.5-20260909.safetensors', 'ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3'
B_RULES = ('G1', 'G2@0.5')
# B' candidates in tie-break priority: G2@0.5, G1, smaller |tau-0.5| (smaller tau first), smaller delta
BP_RULES = ('G2@0.5', 'G1', 'G2@0.4', 'G2@0.6', 'G2@0.3', 'G2@0.7', 'G3@0.1', 'G3@0.2')
CAPS = {'cpu': dict(inner=540, outer=90, hard=645), 'gpu': dict(inner=180, outer=15, hard=210),
        'tb': dict(inner=360, outer=30, hard=405)}  # TB extension: run as 2 shards on 2 runtimes


def gate(p, r, rule):
    r = np.maximum(r, 0)
    if rule == 'G1':
        return p * r
    kind, v = rule.split('@')
    v = float(v)
    if kind == 'G2':
        return np.where(p >= v, r, 0.0)
    return np.where(p >= 0.5 + v, r, np.where(p <= 0.5 - v, 0.0, p * r))


def load(smoke=False):
    X, y, _ = ex.load_inputs(smoke)
    if SPLITS_SHA:
        assert sha(SPLITS) == SPLITS_SHA, 'split file changed'
    splits = json.loads(SPLITS.read_text(encoding='utf-8'))
    assert splits['split_seeds'] == list(SPLIT_SEEDS) and len(splits['ids']) == len(y)
    return X, y, splits


def tabpfn(cand, seed, kind, smoke):
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import download_model, prepend_cache_path
    path = Path(prepend_cache_path(WEIGHT))
    if not path.exists():
        which = 'classifier' if kind == 'clf' else 'regressor'
        if download_model(path, version=ModelVersion.V3_5, which=which, model_name=path.name) != 'ok':
            raise RuntimeError('TabPFN weight download failed; human login/licence needed (Colab secret TABPFN_TOKEN)')
    if sha(path) != WEIGHT_SHA:
        raise ValueError('TabPFN weight hash mismatch')
    cls = TabPFNClassifier if kind == 'clf' else TabPFNRegressor
    return cls.create_default_for_version(
        ModelVersion.V3_5, model_path=path, n_estimators=1 if smoke else TPF[cand], device='cuda',
        inference_precision=torch.float32, fit_mode='fit_preprocessors', memory_saving_mode=True,
        enable_torch_compile=False, n_preprocessing_jobs=1, random_state=seed)


def make(family, cand, seed, kind, smoke):
    return tabpfn(cand, seed, kind, smoke) if family == 'TPF' else ex.estimator(family, cand, seed, kind, smoke)


def init(smoke):
    from threadpoolctl import threadpool_info
    ex._STATE.update(data=load(smoke), smoke=smoke, make=make,
                     threads=[dict(api=i.get('internal_api'), n=i.get('num_threads')) for i in threadpool_info()])


def spec_id(*s):
    return ('-'.join(map(str, s)), *s)


def inner_specs(host):
    specs = []
    for name in NAMES:
        for fold in FOLDS:
            for k in range(3):
                base = (name, SEED, fold, 'inner', k)
                if host == 'cpu':
                    specs += [spec_id(*base, 'HGB', c, kind) for c in HGB for kind in ('reg', 'clf', 'pos')]
                elif host == 'gpu':
                    specs += [spec_id(*base, 'TPF', c, 'reg') for c in TPF]
                else:  # TB: p and r share the TabPFN row
                    specs += [spec_id(*base, 'TPF', c, kind) for c in TPF for kind in ('clf', 'pos')]
    assert len(specs) == CAPS[host]['inner']
    return specs


def outer_specs(host, selection):
    specs = []
    for key, unit in selection['units'].items():
        name, fold = key.split('-')
        base = (name, SEED, int(fold), 'outer', None)
        s = unit['selected']
        if host == 'tb':  # selection_tb.json: TB's row for p and r
            c = s['TB'].split('-')[0]
            specs += [spec_id(*base, 'TPF', c, 'clf'), spec_id(*base, 'TPF', c, 'pos')]
            continue
        if host == 'gpu':
            if 'T' in s:
                specs.append(spec_id(*base, 'TPF', s['T'], 'reg'))
            continue
        b = s['B'].split('-')[0]
        specs += [spec_id(*base, 'HGB', s['A'], 'reg'), spec_id(*base, 'HGB', b, 'clf'),
                  spec_id(*base, 'HGB', b, 'pos'), spec_id(*base, 'RF', 'R01', 'reg'),
                  spec_id(*base, 'CAT', 'C04', 'reg')]
        if b != s['A']:  # ablation 2: B's row on all rows (identical to A's fit otherwise)
            specs.append(spec_id(*base, 'HGB', b, 'reg'))
    assert len(specs) <= CAPS[host]['outer'] and len({s[0] for s in specs}) == len(specs)
    return specs


def env(host, workers):
    e = ex.env_record(workers)
    e.update(protocol_sha256=sha(PROTOCOL), lock_sha256=sha(LOCKS[host]), host=host,
             splits_sha256=sha(SPLITS), inputs=ex.INPUTS)
    if host != 'cpu':  # never touch CUDA in the parent process; workers initialise it themselves
        import subprocess
        from importlib.metadata import version
        e['packages'].update({p: version(p) for p in ('torch', 'tabpfn')})
        e['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
        e['tabpfn_weight'] = dict(filename=WEIGHT, sha256=WEIGHT_SHA)
    return e


# ------------------------------------------------------------------ splits
def make_splits(out):
    sys.path.insert(0, str(ROOT / 'final_project/matbench_expt_is_metal/src/grouped_classifier'))
    from spec import check_partition, partitions
    _, y, old = ex.load_inputs()
    groups, pos, universe = np.array(old['groups']), (y > 0).astype(int), np.arange(len(y))
    old_tests = [set(f['test']) for f in old['folds']['grouped']]
    folds, audit = {}, []
    for seed, name in zip(SPLIT_SEEDS, NAMES):
        folds[name], seen = [], []
        for fold, (train, test) in enumerate(partitions(universe, pos, groups, 5, True, seed=seed)):
            check_partition(train, test, universe, pos, groups)
            inner = []
            for k, (tr, va) in enumerate(partitions(train, pos, groups, 3, True, seed=seed)):
                check_partition(tr, va, train, pos, groups)
                inner.append(va.tolist())
            assert sorted(sum(inner, [])) == sorted(train.tolist())
            seen += test.tolist()
            folds[name].append(dict(train=train.tolist(), test=test.tolist(), inner=inner))
            audit.append(dict(split=name, fold=fold, n_train=len(train), n_test=len(test),
                              test_positive=int(pos[test].sum()), test_groups=len(set(groups[test])),
                              max_row_overlap_with_5910=max(len(set(test) & o) for o in old_tests) / len(test)))
        assert sorted(seen) == universe.tolist()
    signatures = [frozenset(frozenset(f['test']) for f in folds[n]) for n in NAMES]
    signatures.append(frozenset(frozenset(o) for o in old_tests))
    assert len(set(signatures)) == len(signatures), 'splits are not distinct'
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'splits_robustness.json', dict(split_seeds=list(SPLIT_SEEDS), ids=old['ids'], groups=old['groups'],
                                             folds=folds, source_splits_sha256=ex.INPUTS[list(ex.INPUTS)[1]]))
    import pandas as pd
    pd.DataFrame(audit).to_csv(out / 'split_audit.csv', index=False)
    print(pd.DataFrame(audit).to_string(index=False))
    print('SPLITS SHA256', sha(out / 'splits_robustness.json'))


# ------------------------------------------------------------------ pilot (synthetic labels, GPU only)
def pilot(out):
    import torch
    X, _, splits = load()
    y = np.random.default_rng(0).choice([0.0, 1.0], size=len(X)) * np.random.default_rng(1).gamma(2.0, 1.0, len(X))
    train = max((np.array(f['train']) for n in NAMES for f in splits['folds'][n]), key=len)
    query = np.setdiff1d(np.arange(len(X)), train)
    rows = []
    for kind in ('reg', 'clf', 'pos'):
        tr = train[y[train] > 0] if kind == 'pos' else train
        target = (y[tr] > 0).astype(int) if kind == 'clf' else y[tr]
        torch.cuda.reset_peak_memory_stats()
        model = tabpfn('T04', SEED, kind, False)
        t0 = time.time()
        model.fit(X[tr], target)
        t1 = time.time()
        _ = model.predict_proba(X[query]) if kind == 'clf' else model.predict(X[query])
        t2 = time.time()
        rows.append(dict(kind=kind, n_estimators=TPF['T04'], n_train=len(tr), n_query=len(query),
                         fit_s=round(t1 - t0, 2), predict_s=round(t2 - t1, 2),
                         peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        print(rows[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'pilot.json', dict(synthetic_labels=True, rows=rows, env=env('gpu', 1)))


# ------------------------------------------------------------------ inner selection (Windows)
def select(cpu_run, gpu_run, out, smoke=False):
    _, y, _ = load(smoke)
    t_ok = gpu_run is not None and len([p for p in (gpu_run / 'inner').iterdir() if p.is_dir()
                                        and not p.name.startswith('.')]) == CAPS['gpu']['inner']
    for run, host in ((cpu_run, 'cpu'), (gpu_run, 'gpu')):
        if run is None or (host == 'gpu' and not t_ok):
            continue
        for spec in inner_specs(host):
            assert ex.verified(run / 'inner', spec[0]) is not None, spec[0]
    units, table = {}, []
    for name in NAMES:
        for fold in FOLDS:
            key = f'{name}-{fold}'

            def get(run, k, fam, cand, kind):
                d = run / 'inner' / f'{name}-{SEED}-{fold}-inner-{k}-{fam}-{cand}-{kind}'
                return np.load(d / 'pred.npy'), np.load(d / 'rows.npy')

            def direct(run, fam, cand):
                return float(np.mean([mae(np.maximum(p, 0), y[r]) for p, r in
                                      (get(run, k, fam, cand, 'reg') for k in range(3))]))

            def hurdle(cand, rule):
                vals = []
                for k in range(3):
                    p, r1 = get(cpu_run, k, 'HGB', cand, 'clf')
                    reg, r2 = get(cpu_run, k, 'HGB', cand, 'pos')
                    assert np.array_equal(r1, r2)
                    vals.append(mae(gate(p, reg, rule), y[r1]))
                return float(np.mean(vals))

            scores = {'A': [(c, direct(cpu_run, 'HGB', c)) for c in HGB],
                      'B': [(f'{c}-{g}', hurdle(c, g)) for c in HGB for g in B_RULES]}
            sel = {fam: pick(s) for fam, s in scores.items()}
            b_row = sel['B'].split('-')[0]
            scores['Bp'] = [(f'{b_row}-{g}', hurdle(b_row, g)) for g in BP_RULES]
            sel['Bp'] = pick(scores['Bp'])
            if t_ok:
                scores['T'] = [(c, direct(gpu_run, 'TPF', c)) for c in TPF]
                sel['T'] = pick(scores['T'])
                a, t = dict(scores['A'])[sel['A']], dict(scores['T'])[sel['T']]
                sel['S'] = pick([('A', a), ('T', t)])
            units[key] = dict(selected=sel, scores={f: dict(s) for f, s in scores.items()})
            for fam, s in scores.items():
                table += [dict(unit=key, family=fam, cand=c, inner_mae=v, selected=c == sel[fam]) for c, v in s]
    receipts = {host: {p.name: sha(p / 'receipt.json') for p in sorted((run / 'inner').iterdir())
                       if p.is_dir() and not p.name.startswith('.')}
                for run, host in ((cpu_run, 'cpu'), (gpu_run, 'gpu')) if run is not None and (host == 'cpu' or t_ok)}
    envs = {host: json.loads((run / 'env.json').read_text(encoding='utf-8'))
            for run, host in ((cpu_run, 'cpu'), (gpu_run, 'gpu')) if run is not None and (host == 'cpu' or t_ok)}
    for run in (cpu_run, gpu_run):
        assert run is None or (run / 'SMOKE').exists() == smoke, 'smoke flag mismatch'
    manifest = dict(smoke=smoke, protocol_sha256=sha(PROTOCOL), splits_sha256=sha(SPLITS), t_complete=t_ok,
                    primary='B-S' if t_ok else 'undetermined (T missing): report B-A', units=units,
                    inner_receipts=receipts, envs=envs)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'selection_combined.json'
    if path.exists():
        raise SystemExit('selection_combined.json already exists (sealed); refusing to overwrite')
    dump(path, manifest)
    import pandas as pd
    pd.DataFrame(table).to_csv(out / 'inner_scores.csv', index=False)
    print(f'SELECTION SHA256 {sha(path)} {path}')


def select_tb(runs, out, smoke=False):
    """Seal TB inner selection from the two shard runs; separate from selection_combined.json (protocol)."""
    _, y, _ = load(smoke)
    where = {}
    for run in runs:
        assert (run / 'SMOKE').exists() == smoke, 'smoke flag mismatch'
        for d in (run / 'inner').iterdir():
            if d.is_dir() and not d.name.startswith('.'):
                assert d.name not in where, d.name
                where[d.name] = run
    for spec in inner_specs('tb'):
        assert spec[0] in where and ex.verified(where[spec[0]] / 'inner', spec[0]) is not None, spec[0]
    units, table = {}, []
    for name in NAMES:
        for fold in FOLDS:
            key = f'{name}-{fold}'

            def get(k, cand, kind):
                fid = f'{name}-{SEED}-{fold}-inner-{k}-TPF-{cand}-{kind}'
                d = where[fid] / 'inner' / fid
                return np.load(d / 'pred.npy'), np.load(d / 'rows.npy')

            def hurdle(cand, rule):
                vals = []
                for k in range(3):
                    (p, r1), (reg, r2) = get(k, cand, 'clf'), get(k, cand, 'pos')
                    assert np.array_equal(r1, r2)
                    vals.append(mae(gate(p, reg, rule), y[r1]))
                return float(np.mean(vals))

            scores = [(f'{c}-{g}', hurdle(c, g)) for c in TPF for g in B_RULES]
            units[key] = dict(selected=dict(TB=pick(scores)), scores=dict(TB=dict(scores)))
            table += [dict(unit=key, family='TB', cand=c, inner_mae=v, selected=c == units[key]['selected']['TB'])
                      for c, v in scores]
    manifest = dict(smoke=smoke, protocol_sha256=sha(PROTOCOL), splits_sha256=sha(SPLITS), units=units,
                    inner_receipts={f'tb{i}': {d.name: sha(d / 'receipt.json') for d in sorted((run / 'inner').iterdir())
                                               if d.is_dir() and not d.name.startswith('.')} for i, run in enumerate(runs)},
                    envs={f'tb{i}': json.loads((run / 'env.json').read_text(encoding='utf-8')) for i, run in enumerate(runs)})
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'selection_tb.json'
    if path.exists():
        raise SystemExit('selection_tb.json already exists (sealed); refusing to overwrite')
    dump(path, manifest)
    import pandas as pd
    pd.DataFrame(table).to_csv(out / 'inner_scores_tb.csv', index=False)
    print(f'TB SELECTION SHA256 {sha(path)} {path}')


SOURCES = ('downloads/matbench/matbench_expt_gap.json.gz',
           'final_project/matbench_expt_gap/src/experiment.py', 'final_project/matbench_expt_gap/src/robustness.py',
           'final_project/matbench_expt_gap/reports/issue10_protocol.md',
           'final_project/matbench_expt_gap/reports/robustness_tabpfn_protocol.md',
           'final_project/matbench_expt_gap/environments/experiment/uv.lock',
           'final_project/matbench_expt_gap/environments/tabpfn/pyproject.toml',
           'final_project/matbench_expt_gap/environments/tabpfn/uv.lock',
           'final_project/matbench_expt_gap/runs/colab-issue10-improvement/result/splits.json',
           'final_project/matbench_expt_gap/runs/colab-issue10-improvement/result/magpie/features.npz',
           'final_project/matbench_expt_gap/runs/robustness-splits/splits_robustness.json')


def pack(out):
    """Credential-free source zip for Colab with a per-file SHA256 manifest."""
    import zipfile
    files = {name: sha(ROOT / name) for name in SOURCES}
    with zipfile.ZipFile(out, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in SOURCES:
            z.write(ROOT / name, name)
        z.writestr('manifest.json', json.dumps(files, indent=1, sort_keys=True))
    print('SOURCE ZIP SHA256', sha(out), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('splits', 'pack', 'pilot', 'inner', 'select', 'select-tb', 'outer'))
    ap.add_argument('--host', choices=('cpu', 'gpu', 'tb'))
    ap.add_argument('--shard', type=int, choices=(0, 1), help='TB inner only: half of the 360 fits')
    ap.add_argument('--run', type=Path)
    ap.add_argument('--cpu-run', type=Path)
    ap.add_argument('--gpu-run', type=Path)
    ap.add_argument('--tb-runs', type=Path, nargs=2)
    ap.add_argument('--only-split', choices=NAMES, help='GPU reproduction only: one split (protocol: s5913, 65 fits)')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--selection', type=Path)
    ap.add_argument('--sealed-sha')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.command == 'splits':
        return make_splits(a.out)
    if a.command == 'pack':
        return pack(a.out)
    if a.command == 'pilot':
        return pilot(a.out)
    if a.command == 'select':
        return select(a.cpu_run.resolve(), a.gpu_run.resolve() if a.gpu_run else None, a.out, a.smoke)
    if a.command == 'select-tb':
        return select_tb([r.resolve() for r in a.tb_runs], a.out, a.smoke)
    run = a.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    flag = run / 'SMOKE'
    if a.command == 'inner' and not any(run.iterdir()):
        if a.smoke:
            flag.write_text('synthetic targets; never merge\n', encoding='utf-8')
        dump(run / 'env.json', dict(env(a.host, a.workers), shard=a.shard))
    if a.command == 'outer' and not (run / 'env.json').exists():  # GPU outer runs in a fresh directory
        dump(run / 'env.json', env(a.host, a.workers))
    assert flag.exists() == a.smoke, 'smoke flag does not match run directory'
    assert a.smoke or (PROTOCOL_SHA and sha(PROTOCOL) == PROTOCOL_SHA), 'protocol not frozen or changed'
    cap = CAPS[a.host]
    import multiprocessing
    pool = dict(init=init, mp_context=multiprocessing.get_context('spawn'), serial=True) if a.host != 'cpu' else dict(init=init)
    assert a.only_split is None or a.host == 'gpu', '--only-split is for the GPU reproduction'
    only = (lambda specs: [s for s in specs if s[1] == a.only_split]) if a.only_split else (lambda specs: specs)
    if a.command == 'inner':
        specs, limit = only(inner_specs(a.host)), cap['hard'] - cap['outer']
        if a.host == 'tb':  # two runtimes; each shard's ledger gets half of the inner allowance (2 x 187 <= 375)
            assert a.shard is not None and json.loads((run / 'env.json').read_text(encoding='utf-8'))['shard'] == a.shard
            specs, limit = [s for i, s in enumerate(specs) if i // 8 % 2 == a.shard], limit // 2  # whole (unit, k) blocks
        ex.execute(run, specs, 'inner', a.workers, a.smoke, limit, **pool)
        print('INNER DONE')
    else:
        name = 'selection_tb.json' if a.host == 'tb' else 'selection_combined.json'
        if not a.sealed_sha or sha(a.selection) != a.sealed_sha:
            raise SystemExit(f'{name} SHA256 does not match --sealed-sha; outer test stays closed')
        if not (run / name).exists():
            shutil.copyfile(a.selection, run / name)
        assert sha(run / name) == a.sealed_sha
        selection = json.loads(a.selection.read_text(encoding='utf-8'))
        assert selection['splits_sha256'] == sha(SPLITS) and selection['smoke'] == a.smoke
        assert a.smoke or selection['protocol_sha256'] == PROTOCOL_SHA
        ex.execute(run, only(outer_specs(a.host, selection)), 'outer', a.workers, a.smoke, cap['hard'], **pool)
        print('OUTER DONE')


if __name__ == '__main__':
    main()
