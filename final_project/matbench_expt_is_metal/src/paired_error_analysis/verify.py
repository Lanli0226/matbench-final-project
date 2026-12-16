"""Independent recount for issue #5: rebuild quadrants and metrics from the raw prediction files.

Does not import analyze.py or issue #3 spec.py; it only shares the file layout.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK.parents[1]
RAW = ROOT / 'downloads/matbench/matbench_expt_is_metal.json.gz'
SPLITS = TASK / 'runs/grouped_classifier/splits.json'
OFFICIAL = TASK / 'runs/classifier_comparison/colab-t4-20261126'
GROUPED = TASK / 'runs/grouped_classifier/verified-180'
QUADRANTS = ['both correct', 'RF only correct', 'TabPFN only correct', 'both wrong']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_predictions(protocol, model, seed):
    hashes = json.loads((OFFICIAL / 'artifact_hashes.json').read_text())
    parts = []
    for fold in range(5):
        if protocol == 'official':
            rel = f'{model}/{seed}/fold_{fold}/predictions.csv.gz'
            path, expected = OFFICIAL / rel, hashes[rel]
        else:
            folder = GROUPED / 'grouped' / model / str(seed) / f'fold_{fold}'
            path, expected = folder / 'predictions.csv.gz', json.loads((folder / 'result.json').read_text())['predictions_sha256']
        assert sha(path) == expected, path
        parts.append(pd.read_csv(path, dtype={'id': str}).assign(fold=fold))
    return pd.concat(parts, ignore_index=True).set_index('id')


def main(run):
    with gzip.open(RAW, 'rt', encoding='utf-8') as f:
        labels = {f'mb-expt-is-metal-{i:04d}': int(row[1]) for i, row in enumerate(json.load(f)['data'], 1)}
    splits = json.loads(SPLITS.read_text())
    paired = pd.read_csv(run / 'paired_predictions.csv.gz', dtype={'id': str})
    counts = pd.read_csv(run / 'quadrant_counts.csv')
    confusion = pd.read_csv(run / 'confusion_by_seed.csv')
    folds = pd.read_csv(run / 'paired_folds.csv')
    reference = pd.read_csv(GROUPED / 'paired_folds.csv')
    report = dict(groups=[], max_abs_prob_diff=0.0, max_abs_fold_delta_ba_pp_vs_issue3=0.0)
    for protocol in ('official', 'grouped'):
        fold_of = {splits['ids'][i]: k for k, s in enumerate(splits['folds'][protocol]) for i in s['test']}
        for seed in (5910, 5911, 5912):
            rf, tab = raw_predictions(protocol, 'rf', seed), raw_predictions(protocol, 'tabpfn', seed)
            assert rf.index.is_unique and tab.index.is_unique and len(rf) == len(tab) == 4921
            assert set(rf.index) == set(tab.index) == set(labels)
            tab = tab.loc[rf.index]
            y = np.array([labels[i] for i in rf.index])
            assert (rf.target.to_numpy() == y).all() and (tab.target.to_numpy() == y).all()
            assert (rf.fold == tab.fold).all() and all(fold_of[i] == k for i, k in rf.fold.items())
            ok_rf, ok_tab = (rf.probability > .5).astype(int) == y, (tab.probability > .5).astype(int) == y
            quad = pd.Series(np.where(ok_rf & ok_tab, QUADRANTS[0], np.where(ok_rf, QUADRANTS[1],
                             np.where(ok_tab, QUADRANTS[2], QUADRANTS[3]))), index=rf.index)
            got = quad.value_counts().reindex(QUADRANTS, fill_value=0)
            row = counts[(counts.protocol == protocol) & (counts.seed == seed)].iloc[0]
            assert got.sum() == 4921 and all(got[q] == row[q] for q in QUADRANTS), (protocol, seed)
            mine = paired[(paired.protocol == protocol) & (paired.seed == seed)].set_index('id').loc[rf.index]
            assert (mine.quadrant == quad).all() and (mine.label == y).all() and (mine.fold == rf.fold).all()
            diff = max(np.abs(mine.p_rf - rf.probability).max(), np.abs(mine.p_tabpfn - tab.probability).max())
            report['max_abs_prob_diff'] = max(report['max_abs_prob_diff'], float(diff))
            metrics = {}
            for model, frame in (('rf', rf), ('tabpfn', tab)):
                hard = (frame.probability > .5).astype(int)
                tp, tn = int(((hard == 1) & (y == 1)).sum()), int(((hard == 0) & (y == 0)).sum())
                fp, fn = int(((hard == 1) & (y == 0)).sum()), int(((hard == 0) & (y == 1)).sum())
                c = confusion[(confusion.protocol == protocol) & (confusion.seed == seed) & (confusion.model == model)].iloc[0]
                assert (c.tp, c.tn, c.fp, c.fn) == (tp, tn, fp, fn), (protocol, seed, model)
                ba, auc = balanced_accuracy_score(y, hard), roc_auc_score(y, frame.probability)
                assert abs(c.pooled_ba - ba) < 1e-12 and abs(c.pooled_auc - auc) < 1e-9
                metrics[model] = dict(tp=tp, tn=tn, fp=fp, fn=fn, pooled_ba=ba, pooled_auc=auc)
            for fold in range(5):
                m = rf.fold == fold
                delta = 100 * (balanced_accuracy_score(y[m], (tab.probability[m] > .5).astype(int))
                               - balanced_accuracy_score(y[m], (rf.probability[m] > .5).astype(int)))
                mine_delta = folds[(folds.protocol == protocol) & (folds.seed == seed) & (folds.fold == fold)].delta_ba_pp.item()
                ref = reference[(reference.protocol == protocol) & (reference.model == 'tabpfn') & (reference.baseline == 'rf')
                                & (reference.seed == seed) & (reference.fold == fold)].ba_pp.item()
                assert abs(mine_delta - delta) < 1e-9, (protocol, seed, fold)
                report['max_abs_fold_delta_ba_pp_vs_issue3'] = max(report['max_abs_fold_delta_ba_pp_vs_issue3'], abs(ref - delta))
            report['groups'].append(dict(protocol=protocol, seed=seed, quadrants=got.to_dict(), **metrics))
    assert report['max_abs_prob_diff'] < 1e-9 and report['max_abs_fold_delta_ba_pp_vs_issue3'] < 1e-9
    (run / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Verified {len(report['groups'])}/6 protocol-seed groups: 4,921 one-to-one pairs each; "
          f"quadrants, confusion, pooled BA/AUC and per-fold dBA match; "
          f"max |dBA - issue #3 paired_folds| = {report['max_abs_fold_delta_ba_pp_vs_issue3']:.2e} pp")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
