"""Issue #5: paired RF vs TabPFN error analysis from saved out-of-fold predictions (no training)."""
import argparse
import gzip
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'grouped_classifier'))
import spec  # noqa: E402  issue #3 input/split checks

PROTOCOL_DOC = spec.TASK / 'reports/paired_error_analysis_protocol.md'
OFFICIAL_RUN = spec.HISTORY
GROUPED_RUN = spec.RUN / 'verified-180'
GAP = spec.ROOT / 'downloads/matbench/matbench_expt_gap.json.gz'
GAP_SHA = '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2'
SPLIT_SHA = '93a0a89401136becb19af0e33d90f6043d7cc16be26606ff74787c91b530dc2b'
MODELS = ('rf', 'tabpfn')
QUADRANTS = ('both correct', 'RF only correct', 'TabPFN only correct', 'both wrong')
MIN_SUPPORT = 30
TOL = dict(ba=1e-9, auc=1e-9, brier=1e-6)  # Brier: CSV stores probabilities rounded to ~10 significant digits
FAMILIES = {f: k for k, members in {
    'alkali': 'Li Na K Rb Cs', 'alkaline earth': 'Be Mg Ca Sr Ba',
    '3d TM': 'Sc Ti V Cr Mn Fe Co Ni Cu Zn', '4d TM': 'Y Zr Nb Mo Tc Ru Rh Pd Ag Cd',
    '5d TM': 'Hf Ta W Re Os Ir Pt Au Hg',
    'lanthanide': 'La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu', 'actinide': 'Ac Th Pa U Np Pu',
    'post-transition': 'Al Ga In Tl Sn Pb Bi', 'metalloid': 'B Si Ge As Sb Te',
    'nonmetal': 'H C N P O S Se', 'halogen': 'F Cl Br I', 'noble gas': 'He Ne Ar Kr Xe'}.items() for f in members.split()}
GAP_BINS = ('0', '0<gap<=0.5', '0.5<gap<=3', 'gap>3')


def fraction_key(formula):
    """Same diagnostic key as issue #3 audit_compositions.py: atomic fractions rounded to 12 places."""
    comp = Composition(formula, strict=True)
    return tuple(sorted((s, round(a, 12)) for s, a in comp.fractional_composition.get_el_amt_dict().items()))


def load(protocol, model, seed, fold):
    """Read one fold's predictions after checking its recorded hash; return predictions and stored metrics."""
    if protocol == 'official':
        rel = f'{model}/{seed}/fold_{fold}'
        path = OFFICIAL_RUN / rel / 'predictions.csv.gz'
        expected = json.loads((OFFICIAL_RUN / 'artifact_hashes.json').read_text())[f'{rel}/predictions.csv.gz']
        stored = json.loads((OFFICIAL_RUN / rel / 'metrics.json').read_text())
    else:
        folder = GROUPED_RUN / 'grouped' / model / str(seed) / f'fold_{fold}'
        path = folder / 'predictions.csv.gz'
        stored = json.loads((folder / 'result.json').read_text())
        expected = stored['predictions_sha256']
        stored = stored['metrics']
    if spec.digest(path) != expected:
        raise ValueError(f'Prediction hash mismatch: {path}')
    frame = pd.read_csv(path, dtype={'id': str})
    p = frame.probability.to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or frame.id.duplicated().any():
        raise ValueError(f'Invalid predictions: {path}')
    if 'hard' in frame and not np.array_equal(frame.hard.to_numpy(), (p > .5).astype(int)):
        raise ValueError(f'Stored hard prediction differs from p>0.5: {path}')
    return frame, stored, path


def check_metrics(y, p, stored, path):
    hard = p > .5
    got = dict(ba=balanced_accuracy_score(y, hard), auc=roc_auc_score(y, p), brier=brier_score_loss(y, p))
    if confusion_matrix(y, hard).tolist() != stored['confusion']:
        raise ValueError(f'Confusion differs from stored metrics: {path}')
    diffs = {k: abs(v - stored[k]) for k, v in got.items()}
    if any(diffs[k] > TOL[k] for k in diffs):
        raise ValueError(f'Metric differs from stored value {diffs}: {path}')
    return diffs


def nearest_train_distance(x, train, test):
    scaler = StandardScaler().fit(x[train])
    return pairwise_distances(scaler.transform(x[test]), scaler.transform(x[train])).min(axis=1)


def gap_join(formulas, keys):
    with gzip.open(GAP, 'rt', encoding='utf-8') as stream:
        gap_rows = json.load(stream)['data']
    gap_keys = {}
    for formula, gap in gap_rows:
        if not (np.isfinite(gap) and gap >= 0):
            raise ValueError(f'Invalid gap value for {formula}')
        gap_keys.setdefault(fraction_key(formula), []).append((formula, float(gap)))
    own = pd.Series(keys).value_counts()
    status, gap_value, gap_formula = [], [], []
    for key in keys:
        hits = gap_keys.get(key, [])
        if own[key] > 1:
            status.append('duplicate')
        elif not hits:
            status.append('unmatched')
        elif len(hits) > 1:
            status.append('ambiguous')
        else:
            status.append('matched')
        gap_value.append(hits[0][1] if len(hits) == 1 else np.nan)
        gap_formula.append(';'.join(f for f, _ in hits))
    audit = dict(gap_source=str(GAP.relative_to(spec.ROOT).as_posix()), gap_sha256=GAP_SHA, gap_rows=len(gap_rows),
                 gap_unique_keys=len(gap_keys), gap_keys_with_multiple_rows=sum(len(v) > 1 for v in gap_keys.values()),
                 is_metal_rows=len(keys), is_metal_duplicate_key_rows=int((own[own > 1]).sum()),
                 counts=pd.Series(status).value_counts().to_dict(), unit='eV',
                 key='pymatgen fractional composition, element fractions rounded to 12 places',
                 pymatgen=version('pymatgen'))
    return np.array(status), np.array(gap_value), np.array(gap_formula), audit, gap_keys


def gap_bin(gap):
    if gap == 0:
        return GAP_BINS[0]
    return GAP_BINS[1] if gap <= .5 else GAP_BINS[2] if gap <= 3 else GAP_BINS[3]


def wilson(p, n, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def subgroup_table(paired):
    """Material-level conditional error rates and error shares per stratum; overlapping strata are not independent."""
    strata = {
        'n_elements': lambda r: [str(r.n_elements)],
        'element': lambda r: r.elements.split('-'),
        'family': lambda r: r.families.split('|'),
        'chemsys': lambda r: [r.chemsys],
        'chemsys seen in train fold': lambda r: [str(r.seen_chemsys_in_train)],
        'label': lambda r: ['metal' if r.label else 'nonmetal'],
        'nn distance quartile (exploratory)': lambda r: [r.distance_quartile],
        'gap bin (exploratory, matched non-conflicting)': lambda r: [r.gap_bin] if r.gap_bin else [],
    }
    members = []
    first = paired[paired.seed == paired.seed.min()]
    for kind, fn in strata.items():
        for r in first.itertuples():
            members.extend((r.protocol, kind, value, r.id) for value in fn(r))
    members = pd.DataFrame(members, columns=['protocol', 'stratum_type', 'stratum', 'id'])
    long = members.merge(paired, on=['protocol', 'id'])
    rows = []
    totals = {(p, s, m): (~g[f'correct_{m}']).sum() for (p, s), g in paired.groupby(['protocol', 'seed']) for m in MODELS}
    totals.update({(p, s, 'both_wrong'): (g.quadrant == 'both wrong').sum() for (p, s), g in paired.groupby(['protocol', 'seed'])})
    for (protocol, kind, value), g in long.groupby(['protocol', 'stratum_type', 'stratum']):
        n = g.id.nunique()
        metal = g[g.seed == g.seed.min()].label.sum()
        for model in (*MODELS, 'both_wrong'):
            wrong = (g.quadrant == 'both wrong') if model == 'both_wrong' else ~g[f'correct_{model}']
            per_seed = pd.DataFrame(dict(seed=g.seed, wrong=wrong, fn=wrong & (g.label == 1), fp=wrong & (g.label == 0)))
            per_seed = per_seed.groupby('seed').sum()
            rate = per_seed.wrong / n
            share = pd.Series({s: per_seed.wrong[s] / totals[(protocol, s, model)] for s in per_seed.index})
            lo, hi = wilson(rate.mean(), n)
            rows.append(dict(protocol=protocol, stratum_type=kind, stratum=value, model=model, n_materials=n,
                             n_metal=int(metal), n_nonmetal=int(n - metal), primary=n >= MIN_SUPPORT,
                             errors_mean=per_seed.wrong.mean(), error_rate_mean=rate.mean(),
                             error_rate_seed_sd=rate.std(ddof=1), wilson95_low=lo, wilson95_high=hi,
                             error_share_mean=share.mean(),
                             fn_rate_among_metal=per_seed.fn.mean() / metal if metal else np.nan,
                             fp_rate_among_nonmetal=per_seed.fp.mean() / (n - metal) if n - metal else np.nan))
    return pd.DataFrame(rows)


def select_cases(consistency):
    """Preregistered rule: official, same quadrant in all 3 seeds, 2 per category, distinct chemical systems."""
    pool = consistency[(consistency.protocol == 'official') & consistency.stable
                       & (consistency.modal_quadrant != 'both correct')].copy()
    pool['divergence'] = (pool.p_tabpfn_mean - pool.p_rf_mean).abs()
    pool['confidence'] = ((pool.p_rf_mean - .5).abs() + (pool.p_tabpfn_mean - .5).abs()) / 2
    candidates = []
    for quadrant in QUADRANTS[1:]:
        key = 'confidence' if quadrant == 'both wrong' else 'divergence'
        part = pool[pool.modal_quadrant == quadrant].copy()
        part['rank_key'] = key
        part['rank_value'] = part[key]
        part = part.sort_values([key, 'id'], ascending=[False, True]).reset_index(drop=True)
        part['rank'] = np.arange(1, len(part) + 1)
        chosen, systems, reasons = 0, set(), []
        for r in part.itertuples():
            if chosen == 2:
                reasons.append('not selected: quota of 2 filled')
            elif r.chemsys in systems:
                reasons.append('not selected: chemical system already selected')
            else:
                reasons.append('selected')
                systems.add(r.chemsys)
                chosen += 1
        part['selection'] = reasons
        candidates.append(part)
    return pd.concat(candidates, ignore_index=True)


def figures(out, paired, quadrant_counts, subgroups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    protocols = ('official', 'grouped')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, protocol in zip(axes, protocols):
        q = quadrant_counts[quadrant_counts.protocol == protocol].set_index('seed')[list(QUADRANTS[1:])]
        mean, sd = q.mean(), q.std(ddof=1)
        bars = ax.bar(range(3), mean, yerr=sd, capsize=4, color=['#4C72B0', '#DD8452', '#7f7f7f'])
        ax.bar_label(bars, labels=[f'{m:.0f}' for m in mean], padding=3)
        ax.set_xticks(range(3), list(QUADRANTS[1:]))
        ax.set_title(f'{protocol}: of 4,921 materials per seed')
    axes[0].set_ylabel('materials (mean ± seed SD, 3 seeds)')
    fig.suptitle('Per seed, TabPFN-only-correct materials outnumber RF-only-correct ~2:1; ~6% are wrong for both')
    fig.tight_layout()
    fig.savefig(out / 'quadrants.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for i, protocol in enumerate(protocols):
        for j, model in enumerate(MODELS):
            g = paired[paired.protocol == protocol]
            cm = np.mean([confusion_matrix(s.label, s[f'hard_{model}']) for _, s in g.groupby('seed')], axis=0)
            ax = axes[i, j]
            ax.imshow(cm, cmap='Blues')
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f'{cm[a, b]:.1f}', ha='center', va='center',
                            color='white' if cm[a, b] > cm.max() / 2 else 'black')
            ax.set_xticks([0, 1], ['pred non-metal', 'pred metal'])
            ax.set_yticks([0, 1], ['true non-metal', 'true metal'])
            ax.set_title(f'{protocol} / {"RF" if model == "rf" else "TabPFN"}')
    fig.suptitle('TabPFN has fewer FP and fewer FN than RF in both protocols (mean counts, 3 seeds, 4,921 materials)')
    fig.tight_layout()
    fig.savefig(out / 'confusion.png', dpi=150)
    plt.close(fig)

    fam = subgroups[(subgroups.stratum_type == 'family') & subgroups.primary & subgroups.model.isin(MODELS)]
    order = (fam[(fam.protocol == 'official') & (fam.model == 'rf')]
             .sort_values('error_rate_mean', ascending=False).stratum.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, protocol in zip(axes, protocols):
        for model, color, shift in (('rf', '#4C72B0', -.15), ('tabpfn', '#DD8452', .15)):
            g = fam[(fam.protocol == protocol) & (fam.model == model)].set_index('stratum').loc[order]
            x = np.arange(len(order)) + shift
            ax.errorbar(x, 100 * g.error_rate_mean,
                        yerr=[100 * (g.error_rate_mean - g.wilson95_low), 100 * (g.wilson95_high - g.error_rate_mean)],
                        fmt='o', color=color, capsize=3, label='RF' if model == 'rf' else 'TabPFN')
        n = fam[(fam.protocol == protocol) & (fam.model == 'rf')].set_index('stratum').loc[order].n_materials
        ax.set_xticks(range(len(order)), [f'{o}\n(n={k})' for o, k in zip(order, n)], rotation=45, ha='right', fontsize=8)
        ax.set_title(protocol)
        ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('error rate among materials containing family (%)')
    axes[1].legend()
    fig.suptitle('Halogen- and H/C/N/O/P/S/Se-containing materials err most; TabPFN <= RF in most families\n(mean of 3 seeds; bars: descriptive 95% Wilson, n = materials)')
    fig.tight_layout()
    fig.savefig(out / 'family_error_rate.png', dpi=150)
    plt.close(fig)

    gap = subgroups[(subgroups.stratum_type.str.startswith('gap bin')) & subgroups.model.isin(MODELS)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, protocol in zip(axes, protocols):
        for model, color, shift in (('rf', '#4C72B0', -.12), ('tabpfn', '#DD8452', .12)):
            g = gap[(gap.protocol == protocol) & (gap.model == model)].set_index('stratum').reindex(GAP_BINS).dropna(subset=['n_materials'])
            x = np.array([GAP_BINS.index(b) for b in g.index]) + shift
            ax.errorbar(x, 100 * g.error_rate_mean,
                        yerr=[100 * (g.error_rate_mean - g.wilson95_low), 100 * (g.wilson95_high - g.error_rate_mean)],
                        fmt='o', color=color, capsize=3, label='RF' if model == 'rf' else 'TabPFN')
        n = gap[(gap.protocol == protocol) & (gap.model == 'rf')].set_index('stratum').reindex(GAP_BINS).n_materials
        ax.set_xticks(range(4), [f'{b} eV\n(n={0 if pd.isna(k) else int(k)})' for b, k in zip(GAP_BINS, n)], fontsize=8)
        ax.set_title(protocol)
        ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('error rate (%)')
    axes[1].legend()
    fig.suptitle('Post-hoc: no monotonic gap trend; 0.5-3 eV non-metals are lowest, all intervals overlap (matched expt_gap subset)')
    fig.tight_layout()
    fig.savefig(out / 'gap_error_rate.png', dpi=150)
    plt.close(fig)


def run(out):
    if spec.digest(spec.SPLITS) != SPLIT_SHA or spec.digest(GAP) != GAP_SHA:
        raise ValueError('Split or gap source hash mismatch')
    ids, x, y, formulas = spec.inputs()
    splits = spec.read(spec.SPLITS)
    groups = spec.validate(splits, ids, y)
    comps = [Composition(f, strict=True) for f in formulas]
    elements = ['-'.join(sorted(str(e) for e in c.elements)) for c in comps]
    if elements != groups.tolist():
        raise ValueError('Element sets differ from issue #3 groups')
    unknown = {e for s in elements for e in s.split('-')} - set(FAMILIES)
    if unknown:
        raise ValueError(f'Elements without a family: {sorted(unknown)}')
    families = ['|'.join(sorted({FAMILIES[e] for e in s.split('-')})) for s in elements]
    keys = [fraction_key(f) for f in formulas]
    gap_status, gap_value, gap_formula, join_audit, gap_keys = gap_join(formulas, keys)
    label_conflict = (gap_status == 'matched') & (((y == 1) & (gap_value > 0)) | ((y == 0) & (gap_value == 0)))
    join_audit['label_conflicts'] = int(label_conflict.sum())
    join_audit['label_conflicts_metal_with_gap'] = int(((gap_status == 'matched') & (y == 1) & (gap_value > 0)).sum())
    join_audit['label_conflicts_nonmetal_with_zero_gap'] = int(((gap_status == 'matched') & (y == 0) & (gap_value == 0)).sum())
    join_audit['one_to_one_checked'] = True
    base = pd.DataFrame(dict(id=ids, formula=formulas, label=y, n_elements=[len(c.elements) for c in comps],
                             elements=elements, chemsys=elements, families=families, gap_status=gap_status,
                             gap_ev=gap_value, gap_formula=gap_formula, label_conflict=label_conflict))
    base['gap_bin'] = [gap_bin(g) if s == 'matched' and not c else ''
                       for s, g, c in zip(gap_status, gap_value, label_conflict)]

    frames, checks, sources = [], [], {}
    lookup = {v: i for i, v in enumerate(ids)}
    for protocol in ('official', 'grouped'):
        fold_of = np.full(len(ids), -1)
        distance = np.full(len(ids), np.nan)
        seen = np.zeros(len(ids), bool)
        for k, split in enumerate(splits['folds'][protocol]):
            train, test = np.array(split['train']), np.array(split['test'])
            fold_of[test] = k
            distance[test] = nearest_train_distance(x, train, test)
            train_groups = set(groups[train])
            seen[test] = [groups[i] in train_groups for i in test]
        quart = pd.qcut(distance, 4, labels=['Q1 nearest', 'Q2', 'Q3', 'Q4 farthest']).astype(str)
        for seed in spec.SEEDS:
            per_model = {}
            for model in MODELS:
                parts = []
                for k in range(5):
                    frame, stored, path = load(protocol, model, seed, k)
                    idx = np.array([lookup[i] for i in frame.id])
                    if not np.array_equal(np.sort(idx), np.sort(np.array(splits['folds'][protocol][k]['test']))):
                        raise ValueError(f'Fold membership differs from split file: {path}')
                    if not np.array_equal(frame.target.to_numpy(), y[idx]):
                        raise ValueError(f'Targets differ from original labels: {path}')
                    diffs = check_metrics(y[idx], frame.probability.to_numpy(float), stored, path)
                    checks.append(dict(protocol=protocol, model=model, seed=seed, fold=k, rows=len(frame),
                                       **{f'abs_diff_{m}': v for m, v in diffs.items()}))
                    sources[path.relative_to(spec.TASK).as_posix()] = spec.digest(path)
                    parts.append(frame.assign(fold=k))
                per_model[model] = pd.concat(parts, ignore_index=True)
            rf, tab = per_model['rf'], per_model['tabpfn']
            joined = rf.merge(tab, on='id', how='inner', suffixes=('_rf', '_tabpfn'), validate='one_to_one')
            if (len(joined) != len(ids) or len(rf) != len(ids) or len(tab) != len(ids) or joined.id.nunique() != len(ids)
                    or (joined.fold_rf != joined.fold_tabpfn).any() or (joined.target_rf != joined.target_tabpfn).any()):
                raise ValueError(f'{protocol} {seed}: RF/TabPFN join is not a complete one-to-one match')
            joined = joined.set_index('id').loc[ids].reset_index()
            frame = base.copy()
            frame.insert(0, 'seed', seed)
            frame.insert(0, 'protocol', protocol)
            frame.insert(2, 'fold', joined.fold_rf.to_numpy())
            if not np.array_equal(frame.fold, fold_of):
                raise ValueError('Fold assignment mismatch')
            for model in MODELS:
                p = joined[f'probability_{model}'].to_numpy(float)
                frame[f'p_{model}'] = p
                frame[f'hard_{model}'] = (p > .5).astype(int)
                frame[f'correct_{model}'] = frame[f'hard_{model}'] == y
                frame[f'margin_{model}'] = np.abs(p - .5)
                frame[f'error_type_{model}'] = np.where(frame[f'correct_{model}'], '',
                                                        np.where(y == 1, 'FN', 'FP'))
            frame['quadrant'] = np.select(
                [frame.correct_rf & frame.correct_tabpfn, frame.correct_rf, frame.correct_tabpfn],
                QUADRANTS[:3], QUADRANTS[3])
            frame['seen_chemsys_in_train'] = seen
            frame['nn_train_distance'] = distance
            frame['distance_quartile'] = quart
            frames.append(frame)
    paired = pd.concat(frames, ignore_index=True)
    out.mkdir(parents=True, exist_ok=False)
    paired.to_csv(out / 'paired_predictions.csv.gz', index=False, float_format='%.10g')
    pd.DataFrame(checks).to_csv(out / 'metric_recompute_checks.csv', index=False)

    counts = paired.groupby(['protocol', 'seed']).quadrant.value_counts().unstack(fill_value=0)[list(QUADRANTS)]
    counts['total'] = counts.sum(axis=1)
    if (counts.total != len(ids)).any():
        raise ValueError('Quadrant counts do not sum to 4,921')
    counts = counts.reset_index()
    counts.to_csv(out / 'quadrant_counts.csv', index=False)
    crosstab = (paired.groupby(['protocol', 'seed', 'label', 'error_type_rf', 'error_type_tabpfn']).size()
                .rename('materials').reset_index())
    crosstab.to_csv(out / 'crosstab_by_seed.csv', index=False)

    confusion_rows = []
    for (protocol, seed), g in paired.groupby(['protocol', 'seed']):
        for model in MODELS:
            tn, fp, fn, tp = confusion_matrix(g.label, g[f'hard_{model}']).ravel()
            confusion_rows.append(dict(protocol=protocol, seed=seed, model=model, tn=tn, fp=fp, fn=fn, tp=tp,
                                       pooled_ba=balanced_accuracy_score(g.label, g[f'hard_{model}']),
                                       pooled_auc=roc_auc_score(g.label, g[f'p_{model}'])))
    pd.DataFrame(confusion_rows).to_csv(out / 'confusion_by_seed.csv', index=False)

    fold_rows = []
    for (protocol, seed, fold), g in paired.groupby(['protocol', 'seed', 'fold']):
        ba = {m: balanced_accuracy_score(g.label, g[f'hard_{m}']) for m in MODELS}
        auc = {m: roc_auc_score(g.label, g[f'p_{m}']) for m in MODELS}
        q = g.quadrant.value_counts()
        fold_rows.append(dict(protocol=protocol, seed=seed, fold=fold, n=len(g), ba_rf=ba['rf'], ba_tabpfn=ba['tabpfn'],
                              delta_ba_pp=100 * (ba['tabpfn'] - ba['rf']), delta_auc=auc['tabpfn'] - auc['rf'],
                              **{q_name.replace(' ', '_'): int(q.get(q_name, 0)) for q_name in QUADRANTS}))
    folds = pd.DataFrame(fold_rows)
    folds['net_fixed'] = folds['TabPFN_only_correct'] - folds['RF_only_correct']
    folds.to_csv(out / 'paired_folds.csv', index=False)
    summary = []
    for protocol, g in folds.groupby('protocol', sort=False):
        for metric in ('delta_ba_pp', 'delta_auc', 'RF_only_correct', 'TabPFN_only_correct', 'both_wrong', 'net_fixed'):
            seed_means = g.groupby('seed')[metric].mean()
            summary.append(dict(protocol=protocol, metric=metric, per_fold_mean=g[metric].mean(),
                                seed_sd=seed_means.std(ddof=1), fold_sd=g[metric].std(ddof=1), folds=len(g)))
    pd.DataFrame(summary).to_csv(out / 'paired_summary.csv', index=False)

    consistency = (paired.groupby(['protocol', 'id']).agg(
        formula=('formula', 'first'), label=('label', 'first'), chemsys=('chemsys', 'first'),
        families=('families', 'first'), n_elements=('n_elements', 'first'), fold=('fold', 'first'),
        seen_chemsys_in_train=('seen_chemsys_in_train', 'first'), gap_status=('gap_status', 'first'),
        gap_ev=('gap_ev', 'first'), label_conflict=('label_conflict', 'first'),
        p_rf_mean=('p_rf', 'mean'), p_tabpfn_mean=('p_tabpfn', 'mean'),
        p_rf_seeds=('p_rf', lambda s: ';'.join(f'{v:.4g}' for v in s)),
        p_tabpfn_seeds=('p_tabpfn', lambda s: ';'.join(f'{v:.4g}' for v in s)),
        **{q.replace(' ', '_') + '_seeds': ('quadrant', lambda s, q=q: int((s == q).sum())) for q in QUADRANTS})
        .reset_index())
    counts_cols = [q.replace(' ', '_') + '_seeds' for q in QUADRANTS]
    consistency['stable'] = consistency[counts_cols].max(axis=1) == len(spec.SEEDS)
    consistency['modal_quadrant'] = [QUADRANTS[i] for i in consistency[counts_cols].to_numpy().argmax(axis=1)]
    consistency.to_csv(out / 'material_consistency.csv.gz', index=False, float_format='%.10g')
    stability = (consistency.groupby(['protocol', 'modal_quadrant']).agg(
        materials=('id', 'size'), stable_all_3_seeds=('stable', 'sum')).reset_index())
    stability.to_csv(out / 'material_stability.csv', index=False)

    subgroups = subgroup_table(paired)
    subgroups.to_csv(out / 'subgroup_error_rates.csv', index=False, float_format='%.10g')

    base[base.gap_status == 'matched'].to_csv(out / 'gap_matched.csv', index=False)
    base[base.gap_status == 'unmatched'].to_csv(out / 'gap_unmatched.csv', index=False)
    base[base.gap_status == 'ambiguous'].assign(
        gap_values=[';'.join(f'{f}:{g}' for f, g in gap_keys[k]) for k, s in zip(keys, gap_status) if s == 'ambiguous']
    ).to_csv(out / 'gap_ambiguous.csv', index=False)
    base[base.gap_status == 'duplicate'].to_csv(out / 'gap_duplicate.csv', index=False)
    base[base.label_conflict].to_csv(out / 'gap_label_conflicts.csv', index=False)
    (out / 'join_audit.json').write_text(json.dumps(join_audit, indent=2, default=int), encoding='utf-8')

    candidates = select_cases(consistency)
    keep = ['modal_quadrant', 'rank', 'rank_key', 'rank_value', 'selection', 'id', 'formula', 'label', 'chemsys',
            'families', 'fold', 'p_rf_mean', 'p_tabpfn_mean', 'p_rf_seeds', 'p_tabpfn_seeds', 'gap_status', 'gap_ev',
            'label_conflict', 'seen_chemsys_in_train']
    candidates = candidates[keep]
    grouped_view = consistency[consistency.protocol == 'grouped'].set_index('id')
    candidates['grouped_modal_quadrant'] = grouped_view.modal_quadrant.reindex(candidates.id).to_numpy()
    candidates['grouped_stable'] = grouped_view.stable.reindex(candidates.id).to_numpy()
    candidates.to_csv(out / 'case_candidates.csv', index=False, float_format='%.10g')
    candidates[candidates.selection == 'selected'].to_csv(out / 'cases_selected.csv', index=False,
                                                          float_format='%.10g')

    figures(out, paired, counts, subgroups)
    manifest = dict(
        issue=5, protocol_doc=PROTOCOL_DOC.relative_to(spec.TASK).as_posix(),
        protocol_doc_sha256=spec.digest(PROTOCOL_DOC),
        inputs={**{p.relative_to(spec.ROOT).as_posix(): v for p, v in spec.INPUTS.items()},
                spec.SPLITS.relative_to(spec.ROOT).as_posix(): SPLIT_SHA,
                GAP.relative_to(spec.ROOT).as_posix(): GAP_SHA},
        prediction_files=sources,
        code={p.name: spec.digest(p) for p in (Path(__file__), Path(spec.__file__))},
        python=sys.version.split()[0], platform=platform.platform(),
        versions={k: version(k) for k in ('numpy', 'pandas', 'scikit-learn', 'pymatgen', 'matplotlib')},
        outputs={p.name: spec.digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(counts.to_string(index=False))
    print(f'Wrote {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
