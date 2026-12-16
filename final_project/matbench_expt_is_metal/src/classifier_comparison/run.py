"""Fixed-model comparison. One isolated child per model/fold; resumable artifacts."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import distributions

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)

TASK = Path(__file__).resolve().parents[2]
ROOT = next(p for p in TASK.parents if (p / '.git').exists() or (p / '.comparison_source.json').exists())
BASE = TASK / 'runs/rf_magpie/official-fivefold'
MODELS = ('rf', 'catboost', 'tabicl', 'tabpfn')
SEEDS = (5910, 5911, 5912)
FEATURE_SHA = '0448471da2a9b78b591ae96c36126689cd0974e71ca457f6d75b31d65fb0d35d'
TABPFN_SHA = 'ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(path, value):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def score(y, p):
    p = np.asarray(p)
    if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid positive-class probabilities')
    hard = p > .5
    return dict(ba=float(balanced_accuracy_score(y, hard)), auc=float(roc_auc_score(y, p)),
                accuracy=float(accuracy_score(y, hard)), f1=float(f1_score(y, hard)),
                ap=float(average_precision_score(y, p)), mcc=float(matthews_corrcoef(y, hard)),
                brier=float(brier_score_loss(y, p)), confusion=confusion_matrix(y, hard).tolist())

def inputs():
    raw = ROOT / 'downloads/matbench/matbench_expt_is_metal.json.gz'
    if sha(raw) != '8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887':
        raise ValueError('Original data hash mismatch')
    if sha(BASE / 'features.npz') != FEATURE_SHA:
        raise ValueError('Original feature hash mismatch')
    split = ROOT / 'matbench/matbench_v0.1_validation.json'
    if sha(split) != '94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d':
        raise ValueError('Split hash mismatch')
    with np.load(BASE / 'features.npz', allow_pickle=False) as a:
        ids, x, y = a['ids'], a['x'], a['y']
    if x.shape != (4921, 132) or not np.isfinite(x).all() or len(set(ids)) != 4921:
        raise ValueError('Original matrix changed')
    folds = json.loads(split.read_text())['splits']['matbench_expt_is_metal']
    with gzip.open(raw, 'rt', encoding='utf-8') as stream:
        labels = np.array([row[1] for row in json.load(stream)['data']], dtype=int)
    expected = np.array([f'mb-expt-is-metal-{i:04d}' for i in range(1, 4922)])
    if not np.array_equal(ids, expected) or not np.array_equal(y, labels):
        raise ValueError('Original IDs or labels changed')
    tested = set()
    if set(folds) != {f'fold_{i}' for i in range(5)}:
        raise ValueError('Expected five folds')
    for split in folds.values():
        train, test = split['train'], split['test']
        if (len(set(train)) != len(train) or len(set(test)) != len(test)
                or set(train) & set(test) or set(train) | set(test) != set(ids)
                or tested & set(test)):
            raise ValueError('Invalid official partition')
        tested.update(test)
    if tested != set(ids):
        raise ValueError('Test IDs do not cover original data')
    return ids, x, y, folds

def factory(name, seed):
    if name == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, max_features=11, random_state=seed, n_jobs=2)
    if name == 'catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=1500, depth=6, learning_rate=.03, l2_leaf_reg=5,
                                 random_seed=seed, thread_count=2, verbose=False,
                                 task_type='CPU', allow_writing_files=False)
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback for TFM')
    if name == 'tabicl':
        from huggingface_hub import hf_hub_download
        from tabicl import TabICLClassifier
        file = 'tabicl-classifier-v2-20260212.ckpt'
        path = hf_hub_download('jingang/TabICL', file, revision='d700cf089377a49ad3cf4d74e3e151c84dfe28b8')
        if sha(Path(path)) != 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0':
            raise ValueError('TabICL weight hash mismatch')
        model = TabICLClassifier(model_path=path, checkpoint_version=file, allow_auto_download=False,
                               n_estimators=8, batch_size=1, device='cuda', use_amp=False,
                               use_fa3=False, kv_cache=False, offload_mode='auto', random_state=seed)
        model.comparison_weights = dict(filename=file, sha256=sha(Path(path)),
                                       revision='d700cf089377a49ad3cf4d74e3e151c84dfe28b8')
        return model
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from tabpfn.browser_auth import get_cached_token
    from tabpfn.model_loading import download_model, prepend_cache_path
    if not get_cached_token():
        raise RuntimeError('Human PriorLabs login/license required; set Colab secret TABPFN_TOKEN')
    path = Path(prepend_cache_path('tabpfn-v3.5-20260909.safetensors'))
    if not path.exists():
        result = download_model(path, version=ModelVersion.V3_5, which='classifier', model_name=path.name)
        if result != 'ok':
            raise RuntimeError('TabPFN download/authentication failed; human action required')
    if sha(path) != TABPFN_SHA:
        raise ValueError('TabPFN weight hash mismatch')
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5, model_path=path, n_estimators=8, auto_scale_n_estimators=False, device='cuda',
        inference_precision=torch.float32, fit_mode='fit_preprocessors',
        memory_saving_mode=True, enable_torch_compile=False,
        n_preprocessing_jobs=1, random_state=seed)
    model.comparison_weights = dict(filename=path.name, sha256=sha(path))
    return model

def worker(args):
    ids, x, y, folds = inputs()
    lookup = {key:i for i,key in enumerate(ids)}
    split = folds[args.fold]
    train, test = [np.array([lookup[k] for k in split[part]]) for part in ('train','test')]
    if set(train) & set(test):
        raise ValueError('Overlapping fold')
    model = factory(args.model, args.seed)
    weights = getattr(model, 'comparison_weights', None)
    if weights:
        weight_record = args.output / args.model / 'weights.json'
        weight_record.parent.mkdir(parents=True, exist_ok=True)
        if weight_record.exists() and json.loads(weight_record.read_text()) != weights:
            raise ValueError('Frozen checkpoint changed')
        save(weight_record, weights)
    if args.model in ('tabpfn', 'tabicl'):
        import torch
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model.fit(x[train], y[train])
    fitted = time.monotonic()
    query = x[train[:len(test)]] if args.pilot else x[test]
    p = model.predict_proba(query)[:, list(model.classes_).index(1)]
    predicted = time.monotonic()
    timing = dict(fit_seconds=fitted-started, predict_seconds=predicted-fitted)
    if args.model in ('tabpfn', 'tabicl'):
        timing['torch_peak_vram_bytes'] = torch.cuda.max_memory_allocated()
    folder = args.output / args.model / str(args.seed) / args.fold
    folder.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        score(y[train[:len(test)]], p)  # Validate output only; never save pilot accuracy.
        save(folder / 'pilot.json', dict(passed=True, seconds=time.monotonic()-started, **timing,
                                        context_rows=len(train), query_rows=len(query)))
        return
    frame = pd.DataFrame(dict(id=ids[test], target=y[test], probability=p))
    frame.to_csv(folder / 'predictions.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    save(folder / 'metrics.json', dict(model=args.model, seed=args.seed, fold=args.fold,
                                     **timing,
                                     seconds=time.monotonic()-started,
                                     predictions_sha256=sha(folder/'predictions.csv.gz'), **score(y[test], p)))

def supervise(args):
    args.output.mkdir(parents=True, exist_ok=True)
    import psutil
    if psutil.virtual_memory().available < 8 * 1024**3:
        raise RuntimeError('Less than 8 GiB available RAM')
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free','--format=csv,noheader,nounits'], text=True)
    if 'T4' not in gpu or int(gpu.strip().split(',')[-1]) < 12288:
        raise RuntimeError('Requires dedicated T4 with >=12 GiB free VRAM')
    inputs()
    source = ROOT/'.comparison_source.json'
    commit = (json.loads(source.read_text())['git_commit'] if source.exists() else
              subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip())
    selected = (args.model,) if getattr(args, 'model', None) else MODELS
    manifest = dict(python=platform.python_version(), platform=platform.platform(), gpu=gpu,
                    git_commit=commit, source_transport='uploaded archive' if source.exists() else 'git clone',
                    packages={d.metadata['Name']:d.version for d in distributions()},
                    source_sha256=sha(Path(__file__)),
                    features_sha256=sha(BASE/'features.npz'), models=selected, seeds=[5910,5911,5912],
                    deadline_utc=args.deadline, threshold=.5, no_extra_dataset=True)
    path = args.output/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        if any(old[k] != manifest[k] for k in ('source_sha256','features_sha256','deadline_utc','git_commit','packages')):
            raise ValueError('Cannot resume different code/data')
    else:
        save(path,manifest)
        provenance = args.output/'provenance'
        provenance.mkdir()
        for source in (Path(__file__), Path(__file__).with_name('verify.py'),
                       TASK/'environments/classifier_comparison/uv.lock',
                       TASK/'reports/classifier_comparison_protocol.md'):
            shutil.copy2(source, provenance/source.name)
    status = {}
    for name in selected:
        allowance = 900 if name=='rf' else 1800 if name=='catboost' else 3600
        start=time.monotonic()
        jobs=[(5910,'fold_0',True)] + [(s,f'fold_{f}',False) for s in [5910,5911,5912] for f in range(5)]
        for seed,fold,pilot in jobs:
            folder=args.output/name/str(seed)/fold
            artifact = folder/('pilot.json' if pilot else 'metrics.json')
            if artifact.exists():
                if not pilot and json.loads(artifact.read_text())['predictions_sha256'] != sha(folder/'predictions.csv.gz'):
                    raise ValueError('Corrupt resume artifact')
                continue
            seconds=min(allowance-(time.monotonic()-start), args.deadline-time.time()-900,600)
            if seconds<=0:
                status[name]='budget_exhausted';break
            command=[sys.executable,str(Path(__file__)),'--worker','--model',name,'--seed',str(seed),
                     '--fold',fold,'--output',str(args.output)] + (['--pilot'] if pilot else [])
            folder.mkdir(parents=True,exist_ok=True)
            print('START',name,seed,fold,'pilot' if pilot else 'test',flush=True)
            with (folder/('pilot.log' if pilot else 'execution.log')).open('w',encoding='utf-8') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                peak_rss = 0
                until = time.monotonic() + seconds
                while child.poll() is None and time.monotonic() < until:
                    try:
                        proc = psutil.Process(child.pid)
                        peak_rss = max(peak_rss, sum(p.memory_info().rss for p in [proc]+proc.children(recursive=True)))
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(1)
                if child.poll() is None:
                    child.terminate()
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired: child.kill();child.wait()
                    code=-1
                else:
                    code=child.returncode
            save(folder/('pilot_resources.json' if pilot else 'resources.json'),
                 dict(peak_rss_bytes=peak_rss, exit_code=code, sampled_every_seconds=1))
            if code:
                status[name]='blocked_or_failed: see own worker log';break
            print('DONE',name,seed,fold,flush=True)
        else: status[name]='complete'
        save(args.output/'status.json',status)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,default=0)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--fold')
    args=parser.parse_args()
    worker(args) if args.worker else supervise(args)
