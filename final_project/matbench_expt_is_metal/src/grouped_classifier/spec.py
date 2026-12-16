"""Issue #3: data identity, split manifest and preregistered search spaces."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK.parents[1]
HERE = Path(__file__).resolve().parent
RUN = TASK / 'runs/grouped_classifier'
SPLITS = RUN / 'splits.json'
HISTORY = TASK / 'runs/classifier_comparison/colab-t4-20261126'
FEATURES = TASK / 'runs/rf_magpie/official-fivefold/features.npz'
RAW = ROOT / 'downloads/matbench/matbench_expt_is_metal.json.gz'
OFFICIAL = ROOT / 'matbench/matbench_v0.1_validation.json'
INPUTS = {
    RAW: '8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887',
    FEATURES: '0448471da2a9b78b591ae96c36126689cd0974e71ca457f6d75b31d65fb0d35d',
    OFFICIAL: '94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d',
}
SEEDS = (5910, 5911, 5912)
PROTOCOLS = ('official', 'grouped')
FIXED = ('rf', 'catboost', 'tabicl', 'tabpfn')
MODELS = FIXED + ('rf_tuned', 'catboost_tuned')
WEIGHTS = {
    'tabicl': 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0',
    'tabpfn': 'ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3',
}
SEARCH = {
    'rf': [dict(max_features=f, min_samples_leaf=l, max_depth=d)
           for f,l,d in itertools.product((11, 22, 44), (1, 3), (None, 16))],
    'catboost': [dict(depth=d, learning_rate=r, l2_leaf_reg=l)
                 for d,r,l in itertools.product((6, 4, 8), (.03, .06), (5, 10))],
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_bytes((json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode())
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    for path, expected in INPUTS.items():
        if digest(path) != expected:
            raise ValueError(f'Input hash mismatch: {path}')
    with gzip.open(RAW, 'rt', encoding='utf-8') as stream:
        rows = json.load(stream)['data']
    formulas, targets = zip(*rows)
    ids = np.array([f'mb-expt-is-metal-{i:04d}' for i in range(1, 4922)])
    y = np.array(targets, dtype=int)
    with np.load(FEATURES, allow_pickle=False) as data:
        x = data['x']
        if (x.shape != (4921,132) or not np.isfinite(x).all()
                or not np.array_equal(ids, data['ids']) or not np.array_equal(y, data['y'])
                or sum(y) != 2451):
            raise ValueError('Input IDs, features or labels changed')
    return ids, x, y, formulas


def official_indices(ids):
    lookup = {v:i for i,v in enumerate(ids)}
    official = read(OFFICIAL)['splits']['matbench_expt_is_metal']
    return [tuple(np.array([lookup[k] for k in official[f'fold_{i}'][part]], dtype=int)
                  for part in ('train','test')) for i in range(5)]


def partitions(indices, y, groups, count, grouped, seed=5910):
    split_type = StratifiedGroupKFold if grouped else StratifiedKFold
    splitter = split_type(n_splits=count, shuffle=True, random_state=seed)
    for train, test in splitter.split(indices, y[indices], groups[indices] if grouped else None):
        yield indices[train], indices[test]


def generate(groups, ids, y):
    universe = np.arange(len(ids))
    folds = {}
    for protocol, pairs in (
        ('official', official_indices(ids)),
        ('grouped', partitions(universe,y,groups,5,True)),
    ):
        folds[protocol] = [
            dict(train=train.tolist(), test=test.tolist(),
                 inner=[val.tolist() for _,val in partitions(train,y,groups,3,protocol=='grouped')])
            for train,test in pairs
        ]
    return dict(split_seed=5910, ids=ids.tolist(), groups=groups.tolist(), folds=folds,
                input_sha256={p.relative_to(ROOT).as_posix():v for p,v in INPUTS.items()})


def check_partition(train, test, universe, y, groups=None):
    tr, te, full = set(train), set(test), set(universe)
    if len(tr)!=len(train) or len(te)!=len(test) or tr & te or tr | te != full:
        raise ValueError('Invalid partition membership')
    if set(y[train])!={0,1} or set(y[test])!={0,1}:
        raise ValueError('Both classes required')
    if groups is not None and set(groups[train]) & set(groups[test]):
        raise ValueError('Element-set leakage')


def validate(splits, ids, y):
    if splits['ids']!=ids.tolist() or len(splits['groups'])!=len(ids):
        raise ValueError('Split IDs/groups changed')
    groups = np.array(splits['groups'])
    if splits != generate(groups, ids, y):
        raise ValueError('Manifest differs from frozen split recipe')
    for protocol, folds in splits['folds'].items():
        grouped = groups if protocol=='grouped' else None
        outer_test = []
        for split in folds:
            train = np.array(split['train'])
            test = split['test']
            check_partition(train,test,range(len(y)),y,grouped)
            outer_test.extend(test)
            inner_test = []
            for val in split['inner']:
                inner = train[~np.isin(train,val)]
                check_partition(inner,val,train,y,grouped)
                inner_test.extend(val)
            if sorted(inner_test)!=sorted(train):
                raise ValueError('Inner OOF coverage mismatch')
        if sorted(outer_test)!=list(range(len(y))):
            raise ValueError('Outer OOF coverage mismatch')
    return groups


if __name__ == '__main__':
    from pymatgen.core import Composition
    ids, _, y, formulas = inputs()
    groups = np.array(['-'.join(sorted(str(e) for e in Composition(f, strict=True).elements))
                       for f in formulas])
    manifest = generate(groups,ids,y)
    validate(manifest,ids,y)
    SPLITS.parent.mkdir(parents=True,exist_ok=True)
    if SPLITS.exists() and read(SPLITS)!=manifest:
        raise ValueError('Frozen manifest already exists with different content')
    save(SPLITS,manifest)
    print(digest(SPLITS), len(set(groups)), 'element sets')
