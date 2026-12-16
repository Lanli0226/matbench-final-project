"""Issue #14: fit T and TB on #10's frozen official folds."""
import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np

import experiment as ex
import robustness as rb

PROTOCOL = ex.TASK / 'reports/issue14_protocol.md'
PROTOCOL_SHA = 'a08b7d4b0950508f7bf229dc85d330ed190a7f0f43e4325cabb7bc504c36d379'
AMENDMENT = ex.TASK / 'reports/issue14_protocol_amendment_01.md'
AMENDMENT_SHA = 'ae5f5e6e080ae55c15db7a6f5b65ced7c797f558c3f72db89ec40449af04580d'
INNER_BUDGET, TOTAL_BUDGET = 181, 196
LOCK_SHA = 'e0c4b4d6ab4985435d5b3d3f9dea21f5324fae5fdd4469ddcbed8ae4cd3afb3f'
SPLIT_SHA = tuple(ex.INPUTS.values())[1]


def inner_specs():
    return [rb.spec_id('official', rb.SEED, fold, 'inner', k, 'TPF', cand, kind)
            for fold in ex.FOLDS for k in range(3) for cand in rb.TPF for kind in ('reg', 'clf', 'pos')]


def outer_specs(units):
    specs = []
    assert set(units) == {str(f) for f in ex.FOLDS}
    for fold in ex.FOLDS:
        selected = units[str(fold)]['selected']
        cand, rule = selected['TB'].split('-')
        assert cand in rb.TPF and selected['T'] in rb.TPF and rule in rb.B_RULES
        for row, kind in ((selected['T'], 'reg'), (cand, 'clf'), (cand, 'pos')):
            specs.append(rb.spec_id('official', rb.SEED, fold, 'outer', None, 'TPF', row, kind))
    return specs


def init(smoke):
    ex._init(smoke)
    ex._STATE['make'] = rb.make


def seal(run, path):
    _, y, splits = ex.load_inputs()
    assert not (run / 'outer').exists() and not path.exists()
    manifest = json.loads((run / 'env.json').read_text(encoding='utf-8'))
    assert manifest['protocol_sha256'] == PROTOCOL_SHA and manifest['splits_sha256'] == SPLIT_SHA
    assert manifest['lock_sha256'] == LOCK_SHA and manifest['tabpfn_weight']['sha256'] == rb.WEIGHT_SHA
    assert 'T4' in manifest['gpu'] and manifest['packages']['tabpfn'] == '10.2.0'
    receipts, predictions = {}, {}
    specs = inner_specs()
    assert len(specs) == 180
    assert {p.name for p in (run / 'inner').iterdir() if not p.name.startswith('.')} == {s[0] for s in specs}
    for fit_id, _, _, fold, _, k, _, cand, kind in specs:
        assert ex.verified(run / 'inner', fit_id) is not None, fit_id
        folder = run / 'inner' / fit_id
        rows = np.load(folder / 'rows.npy', allow_pickle=False)
        pred = np.load(folder / 'pred.npy', allow_pickle=False)
        assert np.array_equal(rows, splits['folds']['official'][fold]['inner'][k]), fit_id
        assert pred.shape == rows.shape and np.isfinite(pred).all(), fit_id
        assert kind != 'clf' or ((0 <= pred) & (pred <= 1)).all(), fit_id
        receipts[fit_id] = ex.sha(folder / 'receipt.json')
        predictions[fold, k, cand, kind] = pred

    units = {}
    for fold in ex.FOLDS:
        vals = splits['folds']['official'][fold]['inner']
        scores = {'T': [], 'TB': []}
        for cand in rb.TPF:
            scores['T'].append((cand, float(np.mean([
                ex.mae(np.maximum(predictions[fold, k, cand, 'reg'], 0), y[rows])
                for k, rows in enumerate(vals)]))))
            for rule in rb.B_RULES:
                scores['TB'].append((f'{cand}-{rule}', float(np.mean([
                    ex.mae(rb.gate(predictions[fold, k, cand, 'clf'], predictions[fold, k, cand, 'pos'], rule), y[rows])
                    for k, rows in enumerate(vals)]))))
        units[str(fold)] = dict(selected={m: ex.pick(s) for m, s in scores.items()},
                                scores={m: dict(s) for m, s in scores.items()})
    ledger = run / 'attempts.jsonl'
    entries = [json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines()]
    assert all(a['stage'] == 'inner' for a in entries)
    attempts = [a['fit_id'] for a in entries if 'error' not in a]
    assert len(attempts) == INNER_BUDGET and set(attempts) == set(receipts)
    assert Counter(attempts)[attempts[0]] == 2, 'only the original dispatched job may be retried'
    ex.dump(path, dict(protocol_sha256=PROTOCOL_SHA, splits_sha256=SPLIT_SHA, lock_sha256=LOCK_SHA,
                       amendment_sha256=AMENDMENT_SHA,
                       units=units, inner_receipts=receipts, inner_ledger_sha256=ex.sha(ledger),
                       inner_env_sha256=ex.sha(run / 'env.json')))
    print(f'SELECTION SHA256 {ex.sha(path)} {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('inner', 'seal', 'outer'))
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--sealed-sha')
    args = parser.parse_args()
    assert ex.sha(PROTOCOL) == PROTOCOL_SHA and ex.sha(rb.LOCKS['gpu']) == LOCK_SHA
    assert ex.sha(AMENDMENT) == AMENDMENT_SHA
    if args.stage == 'seal':
        return seal(args.run, args.selection)
    if args.stage == 'outer':
        if not args.sealed_sha or not args.selection or ex.sha(args.selection) != args.sealed_sha:
            raise SystemExit('Selection SHA256 missing or mismatched; outer remains closed')
        selection = json.loads(args.selection.read_text(encoding='utf-8'))
        assert selection['protocol_sha256'] == PROTOCOL_SHA and selection['splits_sha256'] == SPLIT_SHA
        assert selection['lock_sha256'] == LOCK_SHA and selection['amendment_sha256'] == AMENDMENT_SHA
        assert ex.sha(args.run / 'env.json') == selection['inner_env_sha256']
        for name, digest in selection['inner_receipts'].items():
            assert ex.sha(args.run / 'inner' / name / 'receipt.json') == digest
            assert ex.verified(args.run / 'inner', name) is not None
        assert set(selection['inner_receipts']) == {s[0] for s in inner_specs()}
        sealed = args.run / 'selection.json'
        if not sealed.exists():
            assert ex.sha(args.run / 'attempts.jsonl') == selection['inner_ledger_sha256']
            with sealed.open('xb') as handle:
                handle.write(args.selection.read_bytes())
        assert ex.sha(sealed) == args.sealed_sha
        specs = outer_specs(selection['units'])
        assert len(specs) == 15
    else:
        assert not (args.run / 'selection.json').exists(), 'selection already sealed'
        assert (args.run / 'attempts.jsonl').is_file(), 'resume requires the original dispatch ledger'
        specs = inner_specs()
        assert len(specs) == 180
    env = rb.env('gpu', 1)
    env.update(protocol_sha256=PROTOCOL_SHA, splits_sha256=SPLIT_SHA)
    assert 'T4' in env['gpu'] and env['packages']['tabpfn'] == '10.2.0'
    args.run.mkdir(parents=True, exist_ok=True)
    env_path = args.run / ('env.json' if args.stage == 'inner' else 'outer_env.json')
    if not env_path.exists():
        ex.dump(env_path, env)
    ex.execute(args.run, specs, args.stage, 1, False, INNER_BUDGET if args.stage == 'inner' else TOTAL_BUDGET,
               init=init, mp_context=multiprocessing.get_context('spawn'), serial=True)


if __name__ == '__main__':
    main()
