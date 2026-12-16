"""Verify #14 from raw data, frozen splits, receipts and a sealed selection."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from verify_robustness import DATA, TPF, B_RULES, WEIGHT_SHA, first_min, h, rule_pred

TASK = Path(__file__).resolve().parents[1]
TASK_REL = Path('final_project/matbench_expt_gap')
SPLIT_REL = TASK_REL / 'runs/colab-issue10-improvement/result/splits.json'
SPLIT_SHA = '7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6'
PROTOCOL_SHA = 'a08b7d4b0950508f7bf229dc85d330ed190a7f0f43e4325cabb7bc504c36d379'
AMENDMENT_SHA = 'ae5f5e6e080ae55c15db7a6f5b65ced7c797f558c3f72db89ec40449af04580d'
LOCK_SHA = 'e0c4b4d6ab4985435d5b3d3f9dea21f5324fae5fdd4469ddcbed8ae4cd3afb3f'
BASELINE_SHA = 'a53b61f9cda1e07b3c5a8b7b48d1954d22728018ccc16b3f8db05b06e1ea9b61'
FOLDS = range(5)


def inputs(source):
    data = source / 'downloads/matbench/matbench_expt_gap.json.gz'
    assert h(data) == DATA[1] and h(source / SPLIT_REL) == SPLIT_SHA
    assert h(source / TASK_REL / 'reports/issue14_protocol.md') == PROTOCOL_SHA
    assert h(source / TASK_REL / 'reports/issue14_protocol_amendment_01.md') == AMENDMENT_SHA
    assert h(source / TASK_REL / 'environments/tabpfn/uv.lock') == LOCK_SHA
    table = json.loads(gzip.decompress(data.read_bytes()))
    y = np.array([row[1] for row in table['data']])
    splits = json.loads((source / SPLIT_REL).read_text(encoding='utf-8'))
    assert splits['ids'] == [f'mb-expt-gap-{i + 1:04d}' for i in table['index']]
    folds = splits['folds']['official']
    for fold, (train, test) in zip(folds, KFold(5, shuffle=True, random_state=18012019).split(y), strict=True):
        assert fold['train'] == train.tolist() and fold['test'] == test.tolist()
        assert sorted(sum(fold['inner'], [])) == train.tolist()
    return y, splits, folds


def verify_seal(run, seal, y, folds):
    assert (seal['protocol_sha256'], seal['splits_sha256'], seal['lock_sha256']) == (PROTOCOL_SHA, SPLIT_SHA, LOCK_SHA)
    assert seal['amendment_sha256'] == AMENDMENT_SHA
    env_path = run / 'env.json'
    assert h(env_path) == seal['inner_env_sha256']
    env = json.loads(env_path.read_text(encoding='utf-8'))
    assert (env['protocol_sha256'], env['splits_sha256'], env['lock_sha256']) == (PROTOCOL_SHA, SPLIT_SHA, LOCK_SHA)
    assert 'T4' in env['gpu'] and env['packages']['tabpfn'] == '10.2.0'
    assert env['tabpfn_weight']['sha256'] == WEIGHT_SHA
    used = {'inner': set(), 'outer': set()}

    def read(stage, fold, k, cand, kind):
        fit_id = f'official-5910-{fold}-{stage}-{k}-TPF-{cand}-{kind}'
        d = run / stage / fit_id
        receipt = d / 'receipt.json'
        if stage == 'inner':
            assert seal['inner_receipts'][fit_id] == h(receipt), fit_id
        rec = json.loads(receipt.read_text(encoding='utf-8'))
        assert (rec['fit_id'], rec['stage'], rec['fold'], rec['inner'], rec['cand'], rec['kind']) == (
            fit_id, stage, fold, k, cand, kind)
        assert h(d / 'pred.npy') == rec['pred_sha256'] and h(d / 'rows.npy') == rec['rows_sha256'], fit_id
        rows = np.load(d / 'rows.npy', allow_pickle=False)
        pred = np.load(d / 'pred.npy', allow_pickle=False)
        expected = folds[fold]['inner'][k] if stage == 'inner' else folds[fold]['test']
        labels = np.asarray(folds[fold]['train'])
        labels = np.setdiff1d(labels, expected) if stage == 'inner' else labels
        n_train = np.count_nonzero(y[labels] > 0) if kind == 'pos' else len(labels)
        assert rec['n_train'] == n_train and rec['n_pred'] == len(expected), fit_id
        assert rows.tolist() == expected and rows.shape == pred.shape and np.isfinite(pred).all(), fit_id
        assert kind != 'clf' or ((pred >= 0) & (pred <= 1)).all(), fit_id
        used[stage].add(fit_id)
        return pred

    assert set(seal['units']) == {str(fold) for fold in FOLDS}
    for fold, split in enumerate(folds):
        sums = {'T': {cand: [] for cand in TPF},
                'TB': {f'{cand}-{rule}': [] for cand in TPF for rule in B_RULES}}
        for k, idx in enumerate(split['inner']):
            for cand in TPF:
                direct, prob, pos = [read('inner', fold, k, cand, kind) for kind in ('reg', 'clf', 'pos')]
                sums['T'][cand].append(np.abs(direct.clip(0) - y[idx]).mean())
                for rule in B_RULES:
                    sums['TB'][f'{cand}-{rule}'].append(np.abs(rule_pred(prob, pos, rule) - y[idx]).mean())
        unit = seal['units'][str(fold)]
        for method, candidates in sums.items():
            scores = {name: np.mean(values) for name, values in candidates.items()}
            assert set(scores) == set(unit['scores'][method])
            assert all(abs(score - unit['scores'][method][name]) < 1e-12 for name, score in scores.items())
            assert unit['selected'][method] == first_min(scores.items())
    assert len(used['inner']) == 180 and used['inner'] == set(seal['inner_receipts'])
    ledger = (run / 'attempts.jsonl').read_bytes().splitlines(keepends=True)
    entries = [json.loads(line) for line in ledger]
    inner_end = next((i for i, entry in enumerate(entries) if entry['stage'] == 'outer'), len(entries))
    assert hashlib.sha256(b''.join(ledger[:inner_end])).hexdigest() == seal['inner_ledger_sha256']
    assert all(e['stage'] == 'inner' for e in entries[:inner_end])
    inner_fits = [e['fit_id'] for e in entries[:inner_end] if 'error' not in e]
    assert len(inner_fits) == 181 and set(inner_fits) == used['inner']
    assert inner_fits.count(inner_fits[0]) == 2
    return read, used, entries[inner_end:]


def outer_predictions(run, seal, folds, ids, read, used, outer_entries):
    assert len(outer_entries) == 15 and all(e['stage'] == 'outer' and 'error' not in e for e in outer_entries)
    saved = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
    assert saved == seal
    env = json.loads((run / 'outer_env.json').read_text(encoding='utf-8'))
    assert (env['protocol_sha256'], env['splits_sha256'], env['lock_sha256']) == (PROTOCOL_SHA, SPLIT_SHA, LOCK_SHA)
    assert 'T4' in env['gpu'] and env['packages']['tabpfn'] == '10.2.0'
    assert env['tabpfn_weight']['sha256'] == WEIGHT_SHA
    frames = []
    for fold, split in enumerate(folds):
        selected = seal['units'][str(fold)]['selected']
        cand, rule = selected['TB'].split('-')
        direct = read('outer', fold, None, selected['T'], 'reg').clip(0)
        prob, pos = [read('outer', fold, None, cand, kind) for kind in ('clf', 'pos')]
        idx = split['test']
        frames.append(pd.DataFrame(dict(fold=fold, row=idx, id=[ids[i] for i in idx],
                                        T=direct, TB=rule_pred(prob, pos, rule))))
    assert {entry['fit_id'] for entry in outer_entries} == used['outer'] and len(used['outer']) == 15
    assert {p.name for p in (run / 'outer').iterdir() if not p.name.startswith('.')} == used['outer']
    return pd.concat(frames, ignore_index=True)


def verify_metrics(comparison, predictions, y, splits, bench):
    result = json.loads(comparison.read_text(encoding='utf-8'))
    baseline = TASK / 'runs/myLinux-real-20261205/run/outer_predictions.csv.gz'
    assert h(baseline) == BASELINE_SHA
    b = pd.read_csv(baseline).query("protocol == 'official'")
    assert len(b) == 3 * len(y) and (b.groupby(['fold', 'row'])['B'].nunique() == 1).all()
    board = {}
    for entry, digest in result['results_sha256'].items():
        path = bench / f'matbench_v0.1_{entry}/results.json.gz'
        assert h(path) == digest
        board[entry] = json.loads(gzip.decompress(path.read_bytes()))['tasks']['matbench_expt_gap']['results']
    methods = ['T', 'TB', 'B', *board]
    items = {row['entry']: row for row in result['entries']}
    assert set(items) == set(methods)
    groups = np.unique(splits['groups'], return_inverse=True)[1]
    g = int(groups.max()) + 1
    counts, sums, points = [], [], []
    for fold in FOLDS:
        p = predictions[predictions.fold == fold].set_index('row')
        idx = p.index.to_numpy()
        base = b[(b.fold == fold) & (b.seed == 5910)].set_index('row')
        all_preds = [p[key].to_numpy() for key in ('T', 'TB')] + [base.loc[idx, 'B'].to_numpy()]
        for task in board.values():
            data = task[f'fold_{fold}']['data']
            assert set(data) == set(p['id'])
            all_preds.append(np.array([data[i] for i in p['id']]))
        errors = np.abs(np.column_stack(all_preds) - y[idx, None])
        points.append(errors.mean(axis=0))
        counts.append(np.bincount(groups[idx], minlength=g))
        sums.append(np.column_stack([np.bincount(groups[idx], weights=e, minlength=g) for e in errors.T]))
    rng = np.random.default_rng(20261205)
    draws, rejected = [], 0
    remaining = 10_000
    while remaining:
        c = rng.multinomial(g, np.full(g, 1 / g), size=min(250, remaining)).astype(float)
        n = c @ np.transpose(counts)
        ok = (n > 0).all(axis=1)
        rejected += int((~ok).sum())
        draws.append(np.mean([(c[ok] @ s) / n[ok, i, None] for i, s in enumerate(sums)], axis=0))
        remaining -= int(ok.sum())
    boot, points = np.concatenate(draws), np.array(points)
    assert rejected == result['bootstrap_rejected_draws']

    def check(values, samples, reported):
        lo, hi = np.quantile(samples, [0.025, 0.975])
        assert np.allclose([values.mean(), values.std(ddof=1), lo, hi],
                           [reported['mae'], reported['fold_sd'], reported['ci95']['lo'], reported['ci95']['hi']],
                           atol=1e-10, rtol=0)

    for j, name in enumerate(methods):
        check(points[:, j], boot[:, j], items[name])
        assert np.allclose(points[:, j], items[name]['fold_mae'], atol=1e-10, rtol=0)
        for i, ours in enumerate(methods[:3]):
            if i != j:
                check(points[:, i] - points[:, j], boot[:, i] - boot[:, j], items[name][f'{ours}_minus'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('selection', type=Path)
    parser.add_argument('sealed_sha')
    parser.add_argument('--write-predictions', type=Path)
    parser.add_argument('--verify-comparison', type=Path)
    args = parser.parse_args()
    assert h(args.selection) == args.sealed_sha
    seal = json.loads(args.selection.read_text(encoding='utf-8'))
    y, splits, folds = inputs(args.source)
    read, used, ledger = verify_seal(args.run, seal, y, folds)
    if args.write_predictions or args.verify_comparison:
        assert h(args.run / 'selection.json') == args.sealed_sha
        predictions = outer_predictions(args.run, seal, folds, splits['ids'], read, used, ledger)
        if args.write_predictions:
            with args.write_predictions.open('x', encoding='utf-8', newline='') as out:
                predictions.to_csv(out, index=False)
        if args.verify_comparison:
            verify_metrics(args.verify_comparison, predictions, y, splits, TASK.parents[1] / 'benchmarks')
    print(f'Verified {len(used["inner"])} inner and {len(used["outer"])} outer fit receipts')
    if args.verify_comparison:
        print('Verified official five-fold MAE, fold SD and paired element-set intervals')


if __name__ == '__main__':
    main()
