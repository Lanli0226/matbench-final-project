"""Independently check issue #10 artifacts against raw data and published OOF."""
import argparse
import csv
import gzip
import json
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from transfer import AUDIT, FINAL, PROJECT, ROOT, sha, source_names, unpack

GAP = ROOT / 'downloads/matbench/matbench_expt_gap.json.gz'
METAL = ROOT / 'downloads/matbench/matbench_expt_is_metal.json.gz'
OFFICIAL = ROOT / 'matbench/matbench_v0.1_validation.json'
FOLDS = tuple(f'fold_{i}' for i in range(5))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    reader = gzip.open if path.suffix == '.gz' else Path.open
    with reader(path, 'rt', encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify(result):
    receipt = load(result / 'checkpoint.json')
    expected = {'audit': AUDIT, 'features': FINAL}[receipt['stage']]
    assert set(receipt['files']) == expected
    assert {p.relative_to(result).as_posix() for p in result.rglob('*') if p.is_file()} == expected | {'checkpoint.json'}
    assert all(sha(result / path) == checksum for path, checksum in receipt['files'].items())
    assert sha(result / 'splits.json') == receipt['split_sha256']
    assert sha(GAP) == '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2'
    assert sha(METAL) == '8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887'
    original = json.loads(gzip.decompress(GAP.read_bytes()))['data']
    ids = [f'mb-expt-gap-{i:04d}' for i in range(1, len(original)+1)]
    target = dict(zip(ids, (gap for _, gap in original)))
    groups = ['-'.join(sorted(map(str, Composition(formula).elements))) for formula, _ in original]
    formula_by_id = dict(zip(ids, (formula for formula, _ in original)))
    manifest = load(result / 'splits.json')
    assert len(ids) == 4604 and manifest['ids'] == ids and manifest['groups'] == groups
    assert manifest['split_seed'] == 5910 and set(manifest['folds']) == {'grouped', 'official'}
    assert manifest['input_sha256'] == {p.relative_to(ROOT).as_posix(): sha(p) for p in (GAP, OFFICIAL)}
    official = load(OFFICIAL)['splits']['matbench_expt_gap']
    verify_splits(result, ids, groups, target, official, manifest)
    verify_errors(result, target, formula_by_id, official)
    verify_composition(result, original)

    if receipt['stage'] == 'features':
        matrix = result / 'magpie/features.npz'
        assert sha(matrix) == load(matrix.parent / 'preparation.json')['features_npz_sha256']
        featurizer = ElementProperty.from_preset('magpie', impute_nan=True)
        with np.load(matrix, allow_pickle=False) as data:
            assert data['ids'].tolist() == ids and data['feature_names'].tolist() == featurizer.feature_labels()
            assert data['features'].shape == (4604, 132) and np.isfinite(data['features']).all()
            for i in (0, 2301, 4603):
                np.testing.assert_allclose(data['features'][i], featurizer.featurize(Composition(original[i][0])),
                                           rtol=1e-12, atol=1e-12)
    print(f"Verified {receipt['stage']}: 10 historical folds, 4604 IDs, 40 partitions, data join and hashes")


def verify_splits(result, ids, groups, target, official, manifest):
    lookup = {mid: i for i, mid in enumerate(ids)}
    universe = np.arange(len(ids))
    positive = np.array([target[mid] > 0 for mid in ids])
    group_array = np.array(groups)
    original_grouped = list(StratifiedGroupKFold(5, shuffle=True, random_state=5910).split(
        universe, positive, group_array))
    for protocol, folds in manifest['folds'].items():
        grouped = protocol == 'grouped'
        assert len(folds) == 5
        assert sorted(i for fold in folds for i in fold['test']) == universe.tolist()
        for i, (name, fold) in enumerate(zip(FOLDS, folds, strict=True)):
            if grouped:
                tr, te = original_grouped[i]
                assert fold['train'] == tr.tolist() and fold['test'] == te.tolist()
                assert set(group_array[tr]).isdisjoint(group_array[te])
            else:
                assert all(fold[side] == [lookup[mid] for mid in official[name][side]] for side in ('train', 'test'))
            train = np.array(fold['train'])
            split_type = StratifiedGroupKFold if grouped else StratifiedKFold
            checks = split_type(3, shuffle=True, random_state=5910).split(
                train, positive[train], group_array[train] if grouped else None)
            assert fold['inner'] == [train[val].tolist() for _, val in checks]
            assert sorted(i for part in fold['inner'] for i in part) == sorted(train)
            if grouped:
                assert all(set(group_array[val]).isdisjoint(group_array[list(set(train) - set(val))])
                           for val in fold['inner'])
    audit = rows(result / 'split_audit.csv')
    assert {(r['protocol'], r['fold'], r['level']) for r in audit} == {
        (p, f, level) for p in ('official', 'grouped') for f in FOLDS
        for level in ('outer', 'inner_0', 'inner_1', 'inner_2')
    } and len(audit) == 40
    for row in audit:
        fold = manifest['folds'][row['protocol']][FOLDS.index(row['fold'])]
        test = fold['test'] if row['level'] == 'outer' else fold['inner'][int(row['level'][-1])]
        parent = universe if row['level'] == 'outer' else fold['train']
        train = list(set(parent) - set(test))
        shared = set(group_array[train]) & set(group_array[test])
        assert (int(row['n_train']), int(row['n_test']), int(row['test_positive'])) == (
            len(train), len(test), int(positive[test].sum()))
        assert int(row['shared_group_count']) == len(shared)
        assert int(row['test_rows_with_shared_group']) == sum(g in shared for g in group_array[test])
    old = defaultdict(set)
    for row in rows(PROJECT / 'runs/screening-round2/oof.csv.gz'):
        if (row['regime'], row['seed'], row['mode']) == ('element_system', '5910', 'fixed'):
            old[row['fold']].add(lookup[row['id']])
    overlap = rows(result / 'prior_fold_overlap.csv')
    assert len(overlap) == 25 and {(r['new_fold'], r['prior_fold']) for r in overlap} == {
        (a, b) for a in FOLDS for b in FOLDS}
    for row in overlap:
        new = set(manifest['folds']['grouped'][FOLDS.index(row['new_fold'])]['test'])
        prior = old[row['prior_fold']]
        assert int(row['overlapping_ids']) == len(new & prior)
        assert int(row['overlapping_systems']) == len({groups[i] for i in new} & {groups[i] for i in prior})


def close(got, expected):
    assert math.isclose(float(got), expected, abs_tol=1e-12, rel_tol=0), (got, expected)


def verify_errors(result, target, formula_by_id, official):
    hgb = [(f, r['id'], float(r['gap_eV']), float(r['predicted_gap_A_eV'])) for f in FOLDS
           for r in rows(PROJECT / f'runs/official-v1/{f}/predictions.csv')]
    zhuo = [(r['fold'], r['id'], float(r['target']), float(r['pred_gap']))
            for r in rows(PROJECT / 'runs/zhuo-round2/oof.csv.gz')]
    table = rows(result / 'oof_errors.csv')
    records = {(r['model'], r['fold'], r['segment']): r for r in table}
    assert len(records) == len(table) == 48
    near = rows(result / 'near_zero_cases.csv')
    cases = {(r['model'], r['id']): r for r in near}
    assert len(cases) == len(near) == 2 * sum(0 < value <= .5 for value in target.values())
    for model, entries in [('hgb', hgb), ('zhuo', zhuo)]:
        assert len(entries) == len(target) and {mid for _, mid, _, _ in entries} == set(target)
        for fold, mid, truth, pred in entries:
            assert truth == target[mid] and math.isfinite(pred)
            if 0 < truth <= .5:
                row = cases[model, mid]
                assert row['fold'] == fold and row['formula'] == formula_by_id[mid]
                for key, value in [('target', truth), ('prediction', pred), ('signed_error', pred-truth),
                                   ('abs_error', abs(pred-truth))]:
                    close(row[key], value)
        for fold in (*FOLDS, 'pooled'):
            subset = entries if fold == 'pooled' else [r for r in entries if r[0] == fold]
            if fold != 'pooled':
                assert {r[1] for r in subset} == set(official[fold]['test'])
            errors = [(truth, pred, pred-truth) for _, _, truth, pred in subset]
            total = math.fsum(abs(error) for _, _, error in errors)
            for label, choose in [('all', lambda y: True), ('zero', lambda y: y == 0),
                                  ('positive', lambda y: y > 0), ('near_zero', lambda y: 0 < y <= .5)]:
                selected = [(pred, error) for truth, pred, error in errors if choose(truth)]
                err = math.fsum(abs(error) for _, error in selected)
                row = records[model, fold, label]
                assert int(row['n']) == len(selected)
                assert int(row['predicted_zero']) == sum(pred == 0 for pred, _ in selected)
                for key, value in [('mae_eV', err/len(selected)), ('contribution_eV', err/len(errors)),
                                   ('error_share', err/total), ('signed_bias_eV', mean(e for _, e in selected))]:
                    close(row[key], value)
    with (result / 'oof_fold_summary.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        columns, stats = next(reader)[2:], next(reader)[2:]
        assert next(reader) == ['model', 'segment', *([''] * len(columns))]
        for model, label, *values in reader:
            for column, statistic, got in zip(columns, stats, values, strict=True):
                numbers = [float(records[model, f, label][column]) for f in FOLDS]
                close(got, {'mean': mean, 'std': stdev}[statistic](numbers))


def verify_composition(result, original):
    observed = load(result / 'data_audit.json')
    mappings = []
    metal = json.loads(gzip.decompress(METAL.read_bytes()))['data']
    for rows_, prefix, field in [(original, 'mb-expt-gap', 'gap_eV'), (metal, 'mb-expt-is-metal', 'is_metal')]:
        res = defaultdict(list)
        for i, (formula, value) in enumerate(rows_, 1):
            comp = Composition(formula).fractional_composition
            key = tuple(sorted((str(e), round(comp[e], 12)) for e in comp.elements))
            res[key].append(dict(id=f'{prefix}-{i:04d}', formula=formula, **{field: value}))
        mappings.append(res)
    gap_by_key, metal_by_key = mappings
    shared = sorted(gap_by_key.keys() & metal_by_key.keys())
    singles = [key for key in shared if len(gap_by_key[key]) == len(metal_by_key[key]) == 1]
    assert observed['gap_rows'] == len(original) and observed['metal_rows'] == len(metal)
    assert observed['zero_rows'] == sum(gap == 0 for _, gap in original)
    assert observed['shared_compositions'] == len(shared) and observed['one_to_one'] == len(singles)
    assert observed['gap_unique_compositions'] == len(gap_by_key)
    assert observed['metal_unique_compositions'] == len(metal_by_key)
    assert observed['gap_rows_on_shared_keys'] == sum(len(gap_by_key[k]) for k in shared)
    assert observed['metal_rows_on_shared_keys'] == sum(len(metal_by_key[k]) for k in shared)
    single_keys = set(singles)
    assert observed['ambiguous'] == [dict(gap=gap_by_key[k], metal=metal_by_key[k]) for k in shared if k not in single_keys]
    assert observed['one_to_one_label_conflicts'] == [
        dict(gap=gap_by_key[k][0], metal=metal_by_key[k][0]) for k in singles
        if (gap_by_key[k][0]['gap_eV'] == 0) != bool(metal_by_key[k][0]['is_metal'])]
    assert observed['gap_duplicate_compositions'] == [gap_by_key[k] for k in sorted(gap_by_key) if len(gap_by_key[k]) > 1]
    assert observed['conflicting_metal_duplicate_compositions'] == [
        metal_by_key[k] for k in sorted(metal_by_key) if {r['is_metal'] for r in metal_by_key[k]} == {0, 1}]


def import_snapshot(archive, checksum, source_sha, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory)
        staged = root / 'verified'
        inventory = unpack(archive, checksum, staged, 'snapshot')
        state = load(staged / 'run_state.json')
        assert state['status'] == 'complete' and state['runtime'] == 'Google Colab'
        assert state['source_sha256'] == source_sha
        source = unpack(staged / 'source.zip', source_sha, root / 'source', 'source')
        assert source['files'] == {name: sha(ROOT / name) for name in source_names()}
        assert load(staged / 'result/checkpoint.json')['stage'] == 'features'
        verify(staged / 'result')
        published = root / 'published'
        published.mkdir()
        (staged / 'result').rename(published / 'result')
        for name in ('execution.log', 'run_state.json', 'inventory.json'):
            shutil.copy2(staged / name, published / name)
        (published / 'import_receipt.json').write_text(json.dumps(dict(
            archive_sha256=checksum, source_sha256=source_sha, backup=inventory['created_utc'],
        ), indent=2) + '\n', encoding='utf-8')
        published.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--import-to', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--source-sha256')
    args = parser.parse_args()
    if args.import_to:
        if not args.sha256 or not args.source_sha256:
            parser.error('--import-to requires --sha256 and --source-sha256')
        import_snapshot(args.path, args.sha256, args.source_sha256, args.import_to)
    else:
        verify(args.path)

