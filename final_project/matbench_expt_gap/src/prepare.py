"""Issue #10 preparation from official data and historical OOF. No model training."""
import argparse
import math
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition

TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / 'matbench_expt_is_metal/src/grouped_classifier')]
from audit_band_gaps import official_rows
from prepare_features import GAP_SHA256, prepare
from spec import INPUTS, OFFICIAL, RAW, ROOT, check_partition, digest, partitions, read, save

GAP = ROOT / 'downloads/matbench/matbench_expt_gap.json.gz'
RUNS = PROJECT / 'runs'
HGB = RUNS / 'official-v1'
ZHUO = RUNS / 'zhuo-round2'
OLD = RUNS / 'screening-round2/oof.csv.gz'
PAIRED = PROJECT / 'matbench_expt_is_metal/runs/paired_error_analysis/v1-20261202/join_audit.json'
FOLDS = tuple(f'fold_{i}' for i in range(5))
NEAR_ZERO = .5


def inputs():
    rows = official_rows(GAP, GAP_SHA256)
    ids = np.array([f'mb-expt-gap-{i:04d}' for i in range(1, len(rows) + 1)])
    formulas, values = zip(*rows)
    y = np.array(values, dtype=float)
    assert len(ids) == 4604 and np.count_nonzero(y == 0) == 2450 and np.isfinite(y).all() and (y >= 0).all()
    assert digest(OFFICIAL) == INPUTS[OFFICIAL]
    official = read(OFFICIAL)['splits']['matbench_expt_gap']
    assert set(official) == set(FOLDS)
    return ids, formulas, y, official


def errors(ids, formulas, y, official, out):
    truth = pd.DataFrame({'formula': formulas, 'target': y}, index=ids)
    hgb = pd.concat([
        pd.read_csv(HGB / fold / 'predictions.csv').assign(fold=fold)
        for fold in FOLDS
    ]).rename(columns={'gap_eV': 'target', 'predicted_gap_A_eV': 'prediction'})
    zhuo = pd.read_csv(ZHUO / 'oof.csv.gz').rename(columns={'pred_gap': 'prediction'})
    zhuo_stored = {row['fold']: row['mae'] for row in read(ZHUO / 'summary.json')['folds']}
    stats, cases = [], []
    for model, frame in [('hgb', hgb), ('zhuo', zhuo)]:
        frame = frame.set_index('id', verify_integrity=True)
        assert set(frame.index) == set(ids) and set(frame.fold) == set(FOLDS)
        assert np.array_equal(frame.target, truth.loc[frame.index, 'target'])
        assert np.isfinite(frame.prediction).all()
        if 'formula' in frame:
            assert np.array_equal(frame.formula, truth.loc[frame.index, 'formula'])
        frame['formula'] = truth.formula
        frame['signed_error'] = frame.prediction - frame.target
        frame['abs_error'] = frame.signed_error.abs()
        for fold in (*FOLDS, 'pooled'):
            part = frame if fold == 'pooled' else frame[frame.fold == fold]
            mae = part.abs_error.mean()
            if fold != 'pooled':
                assert set(part.index) == set(official[fold]['test'])
                expected = read(HGB / fold / 'metrics.json')['mae_A_eV'] if model == 'hgb' else zhuo_stored[fold]
                assert math.isclose(mae, expected, abs_tol=1e-12, rel_tol=0)
            zero = part.target == 0
            masks = {'all': part.target >= 0, 'zero': zero, 'positive': ~zero,
                     'near_zero': (~zero) & (part.target <= NEAR_ZERO)}
            contributions = []
            for segment, mask in masks.items():
                subset = part[mask]
                total = subset.abs_error.sum()
                contribution = total / len(part)
                stats.append(dict(model=model, fold=fold, segment=segment, n=len(subset),
                                  mae_eV=subset.abs_error.mean(), signed_bias_eV=subset.signed_error.mean(),
                                  contribution_eV=contribution, error_share=contribution / mae,
                                  predicted_zero=int((subset.prediction == 0).sum())))
                if segment in ('zero', 'positive'):
                    contributions.append(contribution)
            assert math.isclose(sum(contributions), mae, abs_tol=1e-12, rel_tol=0)
        cases.append(frame.loc[frame.target.gt(0) & frame.target.le(NEAR_ZERO),
                               ['fold', 'formula', 'target', 'prediction', 'signed_error', 'abs_error']]
                     .assign(model=model).reset_index())
    summary = pd.DataFrame(stats)
    summary.to_csv(out / 'oof_errors.csv', index=False)
    summary[summary.fold.isin(FOLDS)].groupby(['model', 'segment'])[
        ['mae_eV', 'signed_bias_eV', 'contribution_eV', 'error_share']
    ].agg(['mean', 'std']).to_csv(out / 'oof_fold_summary.csv')
    pd.concat(cases).sort_values(['model', 'abs_error', 'id'], ascending=[True, False, True]).to_csv(
        out / 'near_zero_cases.csv', index=False)


def composition_keys(formula):
    comp = Composition(formula, strict=True)
    fractions = comp.fractional_composition.get_el_amt_dict()
    return comp.chemical_system, tuple(sorted((element, round(value, 12)) for element, value in fractions.items()))


def composition_audit(ids, formulas, y, keys, out):
    gap, metal = defaultdict(list), defaultdict(list)
    for mid, formula, value, key in zip(ids, formulas, y, keys):
        gap[key].append(dict(id=mid, formula=formula, gap_eV=float(value)))
    for i, (formula, label) in enumerate(official_rows(RAW, INPUTS[RAW]), 1):
        assert type(label) in (int, bool) and label in (0, 1)
        _, key = composition_keys(formula)
        metal[key].append(dict(id=f'mb-expt-is-metal-{i:04d}', formula=formula, is_metal=int(label)))
    shared = gap.keys() & metal.keys()
    one_to_one = {key for key in shared if len(gap[key]) == len(metal[key]) == 1}
    conflicts = [dict(gap=gap[key][0], metal=metal[key][0]) for key in sorted(one_to_one)
                 if (gap[key][0]['gap_eV'] == 0) != bool(metal[key][0]['is_metal'])]
    duplicates = [gap[key] for key in sorted(gap) if len(gap[key]) > 1]
    ambiguous = [dict(gap=gap[key], metal=metal[key]) for key in sorted(shared - one_to_one)]
    metal_conflicts = [metal[key] for key in sorted(metal) if {r['is_metal'] for r in metal[key]} == {0, 1}]
    previous = read(PAIRED)
    assert len(one_to_one) == previous['counts']['matched']
    assert len(conflicts) == previous['label_conflicts'] and len(duplicates) == previous['gap_keys_with_multiple_rows']
    save(out / 'data_audit.json', dict(
        gap_rows=len(ids), zero_rows=int((y == 0).sum()), gap_unique_compositions=len(gap),
        metal_rows=sum(map(len, metal.values())), metal_unique_compositions=len(metal),
        shared_compositions=len(shared), gap_rows_on_shared_keys=sum(len(gap[key]) for key in shared),
        metal_rows_on_shared_keys=sum(len(metal[key]) for key in shared),
        one_to_one=len(one_to_one), one_to_one_label_conflicts=conflicts, ambiguous=ambiguous,
        gap_duplicate_compositions=duplicates, conflicting_metal_duplicate_compositions=metal_conflicts))


def split_audit(ids, formulas, y, official, out):
    chemistry = [composition_keys(formula) for formula in formulas]
    groups = np.array([group for group, _ in chemistry])
    keys = [key for _, key in chemistry]
    positive = (y > 0).astype(int)
    lookup = {mid: i for i, mid in enumerate(ids)}
    universe = np.arange(len(ids))
    official_pairs = [tuple(np.array([lookup[mid] for mid in official[fold][part]])
                            for part in ('train', 'test')) for fold in FOLDS]
    saved = {}
    audit = []
    for protocol, pairs in [('official', official_pairs),
                            ('grouped', partitions(universe, positive, groups, 5, True))]:
        grouped = protocol == 'grouped'
        seen = []
        saved[protocol] = []
        for fold, (train, test) in zip(FOLDS, pairs, strict=True):
            seen.extend(test)
            inner, inner_seen = [], []
            for level, tr, va, parent in [('outer', train, test, universe), *[
                (f'inner_{i}', tr, va, train)
                for i, (tr, va) in enumerate(partitions(train, positive, groups, 3, grouped))
            ]]:
                check_partition(tr, va, parent, positive, groups if grouped else None)
                shared_groups = set(groups[tr]) & set(groups[va])
                shared_compositions = {keys[i] for i in tr} & {keys[i] for i in va}
                if grouped:
                    assert not shared_compositions
                audit.append(dict(protocol=protocol, fold=fold, level=level, n_train=len(tr),
                                  n_test=len(va), train_positive=int(positive[tr].sum()),
                                  test_positive=int(positive[va].sum()),
                                  train_group_count=len(set(groups[tr])), test_group_count=len(set(groups[va])),
                                  shared_group_count=len(shared_groups),
                                  test_rows_with_shared_group=sum(group in shared_groups for group in groups[va]),
                                  shared_composition_count=len(shared_compositions),
                                  test_rows_with_shared_composition=sum(keys[i] in shared_compositions for i in va)))
                if level != 'outer':
                    inner.append(va.tolist())
                    inner_seen.extend(va)
            assert sorted(inner_seen) == sorted(train)
            saved[protocol].append(dict(train=train.tolist(), test=test.tolist(), inner=inner))
        assert sorted(seen) == universe.tolist()
    pd.DataFrame(audit).to_csv(out / 'split_audit.csv', index=False)
    save(out / 'splits.json', dict(split_seed=5910, ids=ids.tolist(), groups=groups.tolist(), folds=saved,
                                  input_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in (GAP, OFFICIAL)}))
    composition_audit(ids, formulas, y, keys, out)

    old = pd.read_csv(OLD, usecols=['regime', 'fold', 'seed', 'mode', 'id', 'system'])
    old = old[(old.regime == 'element_system') & (old.seed == 5910) & (old['mode'] == 'fixed')]
    assert old.id.is_unique and set(old.id) == set(ids) and set(old.fold) == set(FOLDS)
    assert np.array_equal(old.system, groups[[lookup[mid] for mid in old.id]])
    assert old.groupby('system').fold.nunique().max() == 1
    comparisons = []
    for fold, split in zip(FOLDS, saved['grouped'], strict=True):
        new_ids, new_systems = set(ids[split['test']]), set(groups[split['test']])
        for prior, subset in old.groupby('fold'):
            prior_ids, prior_systems = set(subset.id), set(subset.system)
            comparisons.append(dict(new_fold=fold, prior_fold=prior, new_ids=len(new_ids),
                                    prior_ids=len(prior_ids), overlapping_ids=len(new_ids & prior_ids),
                                    new_systems=len(new_systems), prior_systems=len(prior_systems),
                                    overlapping_systems=len(new_systems & prior_systems)))
        assert sum(row['overlapping_ids'] for row in comparisons if row['new_fold'] == fold) == len(new_ids)
        assert sum(row['overlapping_systems'] for row in comparisons if row['new_fold'] == fold) == len(new_systems)
    pd.DataFrame(comparisons).to_csv(out / 'prior_fold_overlap.csv', index=False)


def main(out, stage):
    out.mkdir(parents=True, exist_ok=True)
    ids, formulas, y, official = inputs()
    if stage == 'audit':
        errors(ids, formulas, y, official, out)
        split_audit(ids, formulas, y, official, out)
    else:
        assert (out / 'splits.json').is_file()
        prepare(GAP, out / 'magpie')
        with np.load(out / 'magpie/features.npz', allow_pickle=False) as features:
            assert np.array_equal(features['ids'], ids)
            assert features['features'].shape == (4604, 132) and np.isfinite(features['features']).all()
            assert len(set(features['feature_names'])) == 132
        assert digest(out / 'magpie/features.npz') == read(out / 'magpie/preparation.json')['features_npz_sha256']
    print(f'Passed {stage}, splits SHA256 {digest(out / "splits.json")}')
    save(out / 'checkpoint.json', dict(stage=stage, split_sha256=digest(out / 'splits.json'),
                                       packages={name: version(name) for name in
                                                 ('numpy', 'pandas', 'scikit-learn', 'scipy', 'pymatgen', 'matminer')},
                                       files={p.relative_to(out).as_posix(): digest(p)
                                              for p in sorted(out.rglob('*'))
                                              if p.is_file() and p.name != 'checkpoint.json'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('audit', 'features'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.stage)

