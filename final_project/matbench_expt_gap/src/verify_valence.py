"""Independent issue #15 preflight and evaluation. Imports no training modules."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TASK = Path('final_project/matbench_expt_gap')
METAL = Path('final_project/matbench_expt_is_metal')
DATA = Path('downloads/matbench/matbench_expt_gap.json.gz')
ORIGINAL = TASK / 'runs/colab-issue10-improvement/result'
FEATURES = ORIGINAL / 'magpie/features.npz'
SPLITS = TASK / 'runs/robustness-splits/splits_robustness.json'
SELECTION = TASK / 'runs/robustness-sealed/selection_tb.json'
BASELINE = TASK / 'runs/robustness-summary/outer_predictions.csv.gz'
GROUPS = METAL / 'runs/physical_ablation/preregistered/feature_group_map.csv'
LOCK = TASK / 'environments/tabpfn/uv.lock'
PROTOCOL = TASK / 'reports/issue15_valence_protocol.md'
FROZEN = TASK / 'runs/tb-valence-preregistered'
ARCHIVE_SHA = 'bcf0978750a3569ce81a2c216b1eca2bda626c5af11a04f2ab7f6116560419a9'
WEIGHT_SHA = 'ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3'
SOURCE_HASHES = {
    DATA: '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2',
    FEATURES: '13bb6d1b0c0256e3c1412f89d191d6660522dfd2df03680bbe785b5236216d66',
    ORIGINAL / 'splits.json': '7f93f9ca20dd9e44e121efd89cccfa4e8505553fb33b2fa2048f16ae1603f5d6',
    SPLITS: '5ea081b50ed8c8b4f22b34e956394cdf9c8b890ae6d55b569e8ed22e383781e7',
    SELECTION: '1e90839f14ab268c3245106297cbc20ddf5f18597efd7c983616fecbdd52a99a',
    BASELINE: 'eb3af72b802ac3daf91d1d51f9871c22dc5f2555ecb2dabbe6dcf0675cff49d5',
    LOCK: 'e0c4b4d6ab4985435d5b3d3f9dea21f5324fae5fdd4469ddcbed8ae4cd3afb3f',
}
NAMES = ('s5913', 's5914', 's5915')
C_PROPERTIES = ('NsValence', 'NpValence', 'NdValence', 'NfValence', 'NValence')
STATISTICS = ('minimum', 'maximum', 'range', 'mean', 'avg_dev', 'mode')
ESTIMATORS = {'T01': 4, 'T02': 8, 'T03': 16, 'T04': 32}
MARGINS = {'brier': .005, 'auc': .01, 'zero_false_positive': .02,
           'near_false_negative': .02, 'positive_r_mae': .02}


def h(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(obj, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')


def check_inputs(src):
    for rel, digest in SOURCE_HASHES.items():
        assert h((src / rel).read_bytes()) == digest, rel
    with np.load(src / FEATURES, allow_pickle=False) as features:
        labels = features['feature_names'].tolist()
        ids = features['ids'].tolist()
        assert features['features'].shape == (4604, 132)
    with (src / GROUPS).open(encoding='utf-8', newline='') as inp:
        mapping = list(csv.DictReader(inp))
    assert [int(row['index']) for row in mapping] == list(range(132))
    assert [row['feature'] for row in mapping] == labels
    dropped = [int(row['index']) for row in mapping if 'C' in row['groups'].split('|')]
    c_names = [f'MagpieData {stat} {prop}' for prop in C_PROPERTIES for stat in STATISTICS]
    assert dropped == list(range(48, 78)) and [labels[i] for i in dropped] == c_names
    keep = [i for i in range(132) if i not in dropped]
    assert len(keep) == 102
    table = json.loads(gzip.decompress((src / DATA).read_bytes()))
    assert ids == [f'mb-expt-gap-{i + 1:04d}' for i in table['index']]
    y = np.array([row[1] for row in table['data']], dtype=float)
    splits = json_file(src / SPLITS)
    assert splits['ids'] == ids and len(set(splits['groups'])) == 3705
    assert set(splits['folds']) == set(NAMES)
    for split in NAMES:
        sets = splits['folds'][split]
        assert len(sets) == 5 and sorted(i for fold in sets for i in fold['test']) == list(range(len(ids)))
        groups = np.array(splits['groups'])
        for fold in sets:
            assert sorted(fold['train'] + fold['test']) == list(range(len(ids)))
            assert not set(groups[fold['train']]) & set(groups[fold['test']])
    return y, splits, labels, dropped, keep


def read_fit(read, prefix, split, fold, cand, kind, train, test, y):
    name = f'{split}-5910-{fold}-outer-None-TPF-{cand}-{kind}'
    folder = f'{prefix}{name}/'
    record = read(folder + 'receipt.json')
    r = json.loads(record)
    start = tuple(r[key] for key in ('fit_id', 'protocol', 'seed', 'fold', 'stage', 'inner', 'family', 'cand', 'kind'))
    assert start == (name, split, 5910, fold, 'outer', None, 'TPF', cand, kind), name
    rows, pred = (read(folder + key + '.npy') for key in ('rows', 'pred'))
    assert h(rows) == r['rows_sha256'] and h(pred) == r['pred_sha256'], name
    rows, pred = (np.load(io.BytesIO(raw), allow_pickle=False) for raw in (rows, pred))
    assert np.array_equal(rows, test) and pred.shape == rows.shape and np.isfinite(pred).all(), name
    assert kind != 'clf' or ((pred >= 0) & (pred <= 1)).all(), name
    n_train = np.count_nonzero(y[train] > 0) if kind == 'pos' else len(train)
    assert r['n_train'] == n_train and r['n_pred'] == len(test), name
    return pred, dict(fit_id=name, receipt_sha256=h(record), rows_sha256=r['rows_sha256'],
                      pred_sha256=r['pred_sha256'], n_train=r['n_train'], n_pred=r['n_pred'])


def preflight(src, archive):
    y, splits, labels, dropped, keep = check_inputs(src)
    assert h(archive.read_bytes()) == ARCHIVE_SHA, 'issue #12 original GPU outer ZIP mismatch'
    selection_bytes = (src / SELECTION).read_bytes()
    selection = json.loads(selection_bytes)
    baseline = pd.read_csv(src / BASELINE, float_precision='round_trip').set_index(['split', 'fold', 'row'])
    assert baseline.index.is_unique and len(baseline) == 3 * len(y)
    frames, units = {}, {}
    with ZipFile(archive) as z:
        env_name, = (n for n in z.namelist() if n.endswith('/run-tb/env.json'))
        base = env_name.removesuffix('env.json')
        env_bytes = z.read(env_name)
        env = json.loads(env_bytes)
        assert z.read(base + 'selection_tb.json') == selection_bytes
        assert env['protocol_sha256'] == selection['protocol_sha256']
        assert env['splits_sha256'] == selection['splits_sha256'] == SOURCE_HASHES[SPLITS]
        assert env['lock_sha256'] == SOURCE_HASHES[LOCK] and env['tabpfn_weight']['sha256'] == WEIGHT_SHA
        assert env['inputs'] == {p.as_posix(): SOURCE_HASHES[p] for p in (DATA, FEATURES, ORIGINAL / 'splits.json')}
        assert env['gpu'] == 'Tesla T4' and env['packages']['tabpfn'] == '10.2.0'
        for split in NAMES:
            for fold, rows in enumerate(splits['folds'][split]):
                key = f'{split}-{fold}'
                selected = selection['units'][key]['selected']['TB']
                cand, rule = selected.split('-')
                assert rule == 'G2@0.5'
                train, test = rows['train'], rows['test']
                (p, pr), (r, rr) = [read_fit(z.read, base + 'outer/', split, fold, cand, mode, train, test, y)
                                     for mode in ('clf', 'pos')]
                ref = baseline.loc[(split, fold), :].loc[test]
                assert ref['id'].tolist() == [splits['ids'][i] for i in test]
                assert np.array_equal(ref['target'].to_numpy(), y[test])
                assert np.array_equal(ref['TB'].to_numpy(), np.where(p >= .5, r.clip(0), 0)), key
                units[key] = dict(cand=cand, estimators=ESTIMATORS[cand], seed=5910, rule=rule, p=pr, r=rr)
                frames[key] = (p, r, ref['T'].to_numpy())
        assert {n for n in z.namelist() if n.startswith(base + 'outer/') and n.endswith('/receipt.json')} == {
            f"{base}outer/{unit[k]['fit_id']}/receipt.json" for unit in units.values() for k in ('p', 'r')}
    manifest = dict(
        schema=1, baseline_archive_sha256=ARCHIVE_SHA, baseline_environment_sha256=h(env_bytes),
        baseline_packages=env['packages'], checkpoint_sha256=WEIGHT_SHA, protocol_sha256=h((src / PROTOCOL).read_bytes()),
        files={p.as_posix(): h((src / p).read_bytes()) for p in (*SOURCE_HASHES, GROUPS)},
        drop=dropped, keep=keep, removed_names=[labels[i] for i in dropped], units=units,
        fit_budget=dict(clf=15, pos=15, total_dispatch=30), margins=MARGINS,
    )
    return manifest, y, splits, frames


def metrics(groups, y, p, r, prediction, weights):
    n_groups = weights.shape[1]
    positive, zero, near = y > 0, y == 0, (y > 0) & (y <= .5)
    residual = prediction - y
    re = np.abs(r.clip(0) - y)
    all_rows = np.ones(len(y), dtype=bool)
    pairs = {
        'brier': ((p - positive) ** 2, all_rows),
        'zero_false_positive': (p >= .5, zero),
        'near_false_negative': (p < .5, near),
        'positive_r_mae': (re, positive),
        'near_r_mae': (re, near),
        'mae': (np.abs(residual), all_rows),
        'rmse': (residual ** 2, all_rows),
        'zero_mae': (np.abs(residual), zero),
        'positive_mae': (np.abs(residual), positive),
        'near_mae': (np.abs(residual), near),
    }
    result = {}
    for name, (loss, mask) in pairs.items():
        n = weights @ np.bincount(groups[mask], minlength=n_groups)
        loss_sum = weights @ np.bincount(groups[mask], weights=loss[mask], minlength=n_groups)
        result[name] = np.divide(loss_sum, n, out=np.full(n.shape, np.nan), where=n > 0)
    result['rmse'] = np.sqrt(result['rmse'])
    order = np.argsort(p, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    ordered = weights[:, groups[order]]
    tp = np.add.reduceat(ordered * positive[order], starts, axis=1)
    fp = np.add.reduceat(ordered * zero[order], starts, axis=1)
    area = np.sum(tp * (np.cumsum(fp, axis=1) - .5 * fp), axis=1)
    n = tp.sum(axis=1) * fp.sum(axis=1)
    result['auc'] = np.divide(area, n, out=np.full(n.shape, np.nan), where=n > 0)
    return result


def summarize(units, counts, limit=10000):
    rows, deltas = [], []
    for key, g, y, variants in units:
        scores = {m: metrics(g, y, p, r, z, np.ones((1, counts))) for m, (p, r, z) in variants.items()}
        for m, row in scores.items():
            p = variants[m][0]
            assert np.isclose(row['auc'][0], roc_auc_score(y > 0, p), atol=1e-12)
            rows.append(dict(unit=key, method=m, n=len(y), n_zero=int((y == 0).sum()),
                             n_positive=int((y > 0).sum()), n_near=int(((y > 0) & (y <= .5)).sum()),
                             **{k: float(v[0]) for k, v in row.items()}))
            if m != 'Full':
                deltas.append(dict(unit=key, variant=m, **{k: float(v[0] - scores['Full'][k][0]) for k, v in row.items()}))
    rng = np.random.default_rng(20261206)
    draws = {m: {k: [] for k in tuple(deltas[0])[2:]} for m in ('C(p)', 'C(r)')}
    rejected = 0
    accepted = 0
    while accepted < limit:
        w = rng.multinomial(counts, np.full(counts, 1 / counts), size=min(128, limit - accepted)).astype(float)
        fold_entries = [(g, y, v) for _, g, y, v in units]
        valid = np.ones(len(w), dtype=bool)
        for g, y, _ in fold_entries:
            for mask in (y == 0, y > 0, (y > 0) & (y <= .5)):
                valid &= (w @ np.bincount(g[mask], minlength=counts)) > 0
        rejected += int((~valid).sum())
        w = w[valid]
        if not len(w):
            continue
        sums = {m: {k: np.zeros(len(w)) for k in d} for m, d in draws.items()}
        for g, y, variants in fold_entries:
            full = metrics(g, y, *variants['Full'], w)
            for m in sums:
                new = metrics(g, y, *variants[m], w)
                for k in new:
                    sums[m][k] += (new[k] - full[k]) / len(fold_entries)
        for m, d in sums.items():
            for k, values in d.items():
                draws[m][k].extend(values.tolist())
        accepted += len(w)
    intervals = {}
    for m, d in draws.items():
        intervals[m] = {}
        for k, values in d.items():
            lo, hi = np.quantile(values, [.025, .975]).tolist()
            split_delta = [float(np.mean([row[k] for row in deltas if row['variant'] == m
                                         and row['unit'].startswith(split + '-')])) for split in NAMES]
            item = dict(delta=float(np.mean(split_delta)), ci95=[lo, hi], split_delta=split_delta,
                        split_sd=float(np.std(split_delta, ddof=1)))
            if k in MARGINS:
                margin = MARGINS[k]
                item['within_margin'] = -margin < lo and hi < margin
            intervals[m][k] = item
    return rows, deltas, intervals, rejected


def verify_run(src, baseline, run, output):
    prereg, y, splits, base = preflight(src, baseline)
    assert prereg == json_file(src / FROZEN / 'manifest.json')
    env = json_file(run / 'env.json')
    assert env['manifest_sha256'] == h((src / FROZEN / 'manifest.json').read_bytes())
    assert env['packages'] == prereg['baseline_packages'] and env['gpu'] == 'Tesla T4'
    assert env['lock_sha256'] == SOURCE_HASHES[LOCK] and env['splits_sha256'] == SOURCE_HASHES[SPLITS]
    assert env['tabpfn_weight']['sha256'] == WEIGHT_SHA and env['n_features'] == 102
    assert env['columns_sha256'] == h((src / FROZEN / 'columns.csv').read_bytes())
    ids = np.array(splits['ids'])
    _, group = np.unique(splits['groups'], return_inverse=True)
    read = lambda p: (run / p).read_bytes()
    frames, units, receipt_ids = [], [], set()
    for key, unit in prereg['units'].items():
        split, fold = key.split('-')
        fold = int(fold)
        rows = splits['folds'][split][fold]
        train, test = rows['train'], rows['test']
        p, r, t = base[key]
        p_new, pr = read_fit(read, 'outer/', split, fold, unit['cand'], 'clf', train, test, y)
        r_new, rr = read_fit(read, 'outer/', split, fold, unit['cand'], 'pos', train, test, y)
        receipt_ids.update((pr['fit_id'], rr['fit_id']))
        variants = {}
        for method, p_i, r_i in (('Full', p, r), ('C(p)', p_new, r), ('C(r)', p, r_new)):
            prediction = np.where(p_i >= .5, np.maximum(r_i, 0), 0)
            variants[method] = (p_i, r_i, prediction)
            frames.append(pd.DataFrame(dict(method=method, split=split, fold=fold, row=test, id=ids[test],
                                            group=np.array(splits['groups'])[test], y=y[test], p=p_i, r=r_i,
                                            prediction=prediction, T=t)))
        assert np.array_equal(variants['C(p)'][1], r) and np.array_equal(variants['C(r)'][0], p)
        units.append((key, group[test], y[test], variants))
    assert receipt_ids == {p.parent.name for p in (run / 'outer').glob('*/receipt.json')} and len(receipt_ids) == 30
    attempts = [json.loads(row) for row in (run / 'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(attempts) == 30 and {r['fit_id'] for r in attempts} == receipt_ids
    assert all(r['stage'] == 'outer' and 'error' not in r for r in attempts)
    rows, deltas, intervals, rejected = summarize(units, len(set(group)))
    pred = pd.concat(frames, ignore_index=True)
    assert pred.groupby(['method', 'split'])['id'].nunique().eq(4604).all()
    assert np.array_equal(pred['prediction'].values, np.where(pred['p'] >= .5, pred['r'].clip(lower=0), 0))
    output.mkdir()
    pred.to_csv(output / 'predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(rows).to_csv(output / 'fold_metrics.csv', index=False)
    pd.DataFrame(deltas).to_csv(output / 'paired_fold_deltas.csv', index=False)
    write_json(output / 'verification.json', dict(
        fold_units=len(units), fits=len(receipt_ids), combinations=len(pred), paired_ids_verified=True,
        reused_p_and_r_identical=True, bootstrap_valid=10000, bootstrap_rejected=rejected,
        group_gate_within_margin=all(intervals['C(p)'][m]['within_margin']
                                     for m in ('brier', 'auc', 'zero_false_positive', 'near_false_negative')),
        intervals=intervals,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('baseline_zip', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', type=Path)
    mode.add_argument('--check', type=Path)
    mode.add_argument('--run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.run:
        return verify_run(args.source, args.baseline_zip, args.run, args.out)
    manifest, _, _, _ = preflight(args.source, args.baseline_zip)
    if args.freeze:
        args.freeze.mkdir(parents=True, exist_ok=True)
        path = args.freeze / 'columns.csv'
        with path.open('x', encoding='utf-8', newline='') as out:
            writer = csv.writer(out, lineterminator='\n')
            writer.writerow(('index', 'feature'))
            writer.writerows(zip(manifest['drop'], manifest['removed_names'], strict=True))
        write_json(args.freeze / 'manifest.json', manifest)
    else:
        assert manifest == json_file(args.check / 'manifest.json')
        with (args.check / 'columns.csv').open(encoding='utf-8', newline='') as inp:
            columns = list(csv.DictReader(inp))
        assert [(int(c['index']), c['feature']) for c in columns] == list(zip(manifest['drop'], manifest['removed_names']))
    print('Verified 30 C columns, 102 ordered survivors, 15 fixed units and all 30 Full TB branch receipts')


if __name__ == '__main__':
    main()
