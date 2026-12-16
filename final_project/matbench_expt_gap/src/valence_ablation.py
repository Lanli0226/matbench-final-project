"""Run both pre-registered C-group ablations as one prediction-only GPU batch."""
import argparse
import csv
import functools
import json
import multiprocessing
from pathlib import Path

import experiment as ex
import robustness as rb

FROZEN = ex.TASK / 'runs/tb-valence-preregistered'
PROTOCOL = ex.TASK / 'reports/issue15_valence_protocol.md'


def plans(manifest):
    names = set(manifest['units'])
    assert names == {f'{s}-{f}' for s in rb.NAMES for f in rb.FOLDS}
    specs = []
    for split in rb.NAMES:
        for fold in rb.FOLDS:
            unit = manifest['units'][f'{split}-{fold}']
            cand = unit['cand']
            assert (unit['estimators'], unit['seed'], unit['rule']) == (rb.TPF[cand], rb.SEED, 'G2@0.5')
            for kind in ('clf', 'pos'):
                specs.append(rb.spec_id(split, rb.SEED, fold, 'outer', None, 'TPF', cand, kind))
    return specs


def init(keep, smoke):
    rb.init(smoke)
    matrix, y, splits = ex._STATE['data']
    assert matrix.shape[1] == 132 and len(keep) == 102
    ex._STATE['data'] = (matrix[:, keep], y, splits)


def check_frozen(digest):
    file = FROZEN / 'manifest.json'
    assert ex.sha(file) == digest, 'incorrect pre-registration manifest SHA256'
    manifest = json.loads(file.read_text(encoding='utf-8'))
    assert manifest['protocol_sha256'] == ex.sha(PROTOCOL)
    assert manifest['checkpoint_sha256'] == rb.WEIGHT_SHA
    for rel, expected in manifest['files'].items():
        assert ex.sha(ex.ROOT / rel) == expected, rel
    with (FROZEN / 'columns.csv').open(encoding='utf-8', newline='') as inp:
        cols = list(csv.DictReader(inp))
    dropped = [int(row['index']) for row in cols]
    assert dropped == manifest['drop'] == list(range(48, 78))
    assert [row['feature'] for row in cols] == manifest['removed_names']
    assert manifest['keep'] == [i for i in range(132) if i not in dropped]
    assert manifest['fit_budget'] == dict(clf=15, pos=15, total_dispatch=30)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-sha', required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    assert len(args.commit) == 40 and all(c in '0123456789abcdef' for c in args.commit)
    manifest = check_frozen(args.manifest_sha)
    specs = plans(manifest)
    assert len(specs) == 30
    env = rb.env('tb', 1)
    assert env['gpu'] == 'Tesla T4' and env['packages'] == manifest['baseline_packages']
    env.update(protocol_sha256=ex.sha(PROTOCOL), manifest_sha256=args.manifest_sha,
               columns_sha256=ex.sha(FROZEN / 'columns.csv'), protocol_commit=args.commit, n_features=102)
    if args.preflight:
        for kind in ('clf', 'pos'):
            rb.tabpfn('T04', rb.SEED, kind, False)
        print('T4 environment and shared TabPFN checkpoint verified; 30 jobs frozen', flush=True)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    env_path = args.run / 'env.json'
    if env_path.exists():
        prior = json.loads(env_path.read_text(encoding='utf-8'))
        for key in ('gpu', 'packages', 'manifest_sha256', 'protocol_commit', 'columns_sha256'):
            assert prior[key] == env[key], key
    else:
        ex.dump(env_path, env)
    ex.execute(args.run, specs, 'outer', 1, False, 30, serial=True, mp_context=multiprocessing.get_context('spawn'),
               init=functools.partial(init, manifest['keep']))


if __name__ == '__main__':
    main()
