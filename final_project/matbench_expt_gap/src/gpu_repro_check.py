"""Issue #12 GPU reproduction check (protocol: fresh runtime, split s5913 T inner 60 + outer 5).

usage: gpu_repro_check.py SELECTION_JSON ORIG_INNER_RUN ORIG_OUTER_RUN REPRO_RUN OUT_JSON
Selections must match; per-row max |diff| <= 1e-3 eV; per-unit MAE diff <= 1e-4 eV. Imports no runner code.
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = (ROOT / 'downloads/matbench/matbench_expt_gap.json.gz',
        '783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2')
NAME, SEED, FOLDS, TPF, TIE = 's5913', 5910, range(5), ('T01', 'T02', 'T03', 'T04'), 1e-12
ROW_TOL, MAE_TOL = 1e-3, 1e-4


def load(run, stage, fold, inner, cand):
    d = run / stage / f'{NAME}-{SEED}-{fold}-{stage}-{inner}-TPF-{cand}-reg'
    rec = json.loads((d / 'receipt.json').read_text(encoding='utf-8'))
    assert rec['pred_sha256'] == hashlib.sha256((d / 'pred.npy').read_bytes()).hexdigest(), d.name
    return np.load(d / 'pred.npy'), np.load(d / 'rows.npy')


def main(sel_path, orig_inner, orig_outer, repro, out):
    assert hashlib.sha256(DATA[0].read_bytes()).hexdigest() == DATA[1]
    y = np.array([r[1] for r in json.loads(gzip.decompress(DATA[0].read_bytes()))['data']], dtype=float)
    sel = json.loads(sel_path.read_text(encoding='utf-8'))
    env = json.loads((repro / 'env.json').read_text(encoding='utf-8'))
    assert 'T4' in env['gpu']
    n = sum(1 for d in (repro / 'inner').iterdir() if d.is_dir()), sum(1 for d in (repro / 'outer').iterdir() if d.is_dir())
    assert n == (60, 5), n
    worst, units = 0.0, {}
    for fold in FOLDS:
        scores = {}
        for c in TPF:
            maes = []
            for k in range(3):
                (a, ra), (b, rb) = load(orig_inner, 'inner', fold, k, c), load(repro, 'inner', fold, k, c)
                assert np.array_equal(ra, rb)
                worst = max(worst, float(np.abs(a - b).max()))
                maes.append(np.mean(np.abs(np.maximum(b, 0) - y[rb])))
            scores[c] = float(np.mean(maes))
        best = min(scores.values())
        pick = [c for c in TPF if scores[c] - best <= TIE][0]
        sealed = sel['units'][f'{NAME}-{fold}']['selected']['T']
        (a, ra), (b, rb) = load(orig_outer, 'outer', fold, None, sealed), load(repro, 'outer', fold, None, sealed)
        assert np.array_equal(ra, rb)
        worst = max(worst, float(np.abs(a - b).max()))
        d_mae = abs(np.mean(np.abs(np.maximum(a, 0) - y[ra])) - np.mean(np.abs(np.maximum(b, 0) - y[rb])))
        units[f'{NAME}-{fold}'] = dict(sealed=sealed, repro=pick, same=pick == sealed, outer_mae_abs_diff=float(d_mae))
    ok = (all(u['same'] for u in units.values()) and worst <= ROW_TOL
          and all(u['outer_mae_abs_diff'] <= MAE_TOL for u in units.values()))
    record = dict(passed=ok, max_abs_pred_diff=worst, row_tol=ROW_TOL, mae_tol=MAE_TOL, units=units, gpu=env['gpu'],
                  selection_sha256=hashlib.sha256(sel_path.read_bytes()).hexdigest())
    out.write_text(json.dumps(record, indent=1, sort_keys=True), encoding='utf-8')
    print('PASSED' if ok else 'FAILED', f'max |diff| {worst:.3g} eV;',
          {k: (u['repro'], f"{u['outer_mae_abs_diff']:.2g}") for k, u in units.items()})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]))
