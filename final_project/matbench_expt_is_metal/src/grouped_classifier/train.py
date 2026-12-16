"""Run each preregistered outer job in an isolated process."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import spec


def worker(args):
    sys.path.insert(0, str(spec.HERE.parent/'classifier_comparison'))
    from run import factory, score
    ids, x, y, _ = spec.inputs()
    plan = spec.read(spec.SPLITS)['folds'][args.protocol][args.fold]
    train, test = np.array(plan['train']), np.array(plan['test'])
    folder = args.output/args.protocol/args.model/str(args.seed)/f'fold_{args.fold}'
    name = args.model.removesuffix('_tuned')
    tuned = name != args.model
    candidates = spec.SEARCH[name] if tuned else [{}]
    gpu = name in spec.WEIGHTS
    if gpu:
        import torch
        torch.cuda.reset_peak_memory_stats()

    def fit(config, tr, val):
        model = factory(name,args.seed)
        if config:
            model.set_params(**config)
        start = time.perf_counter()
        model.fit(x[tr],y[tr])
        fitted = time.perf_counter()
        p = model.predict_proba(x[val])[:,list(model.classes_).index(1)].astype(float)
        elapsed = time.perf_counter()
        weights = getattr(model,'comparison_weights',None)
        if gpu and (not weights or weights['sha256'] != spec.WEIGHTS[name]):
            raise ValueError('Checkpoint identity differs')
        return p, dict(fit_seconds=fitted-start,predict_seconds=elapsed-fitted)

    inner = []
    for i, config in enumerate(candidates):
        cache = folder/f'candidate_{i:02d}.json'
        if cache.exists():
            item = spec.read(cache)
            if item['config']!=config or len(item['inner'])!=3:
                raise ValueError('Candidate resume mismatch')
        else:
            vals = []
            for v in plan['inner']:
                tr = train[~np.isin(train,v)]
                p, cost = fit(config,tr,v)
                metrics = score(y[v],p)
                vals.append(dict(ba=metrics['ba'],auc=metrics['auc'],**cost))
            item = dict(config=config,inner=vals)
            spec.save(cache,item)
        inner.append(item)
    def rank(i):
        return tuple(float(np.mean([r[k] for r in inner[i]['inner']])) for k in ('ba','auc')) + (-i,)

    chosen = max(range(len(candidates)),key=rank)
    source = None
    if args.protocol=='official' and not tuned:
        previous = spec.HISTORY/name/str(args.seed)/f'fold_{args.fold}'
        pred = previous/'predictions.csv.gz'
        meta = spec.read(previous/'metrics.json')
        if spec.digest(pred)!=meta['predictions_sha256']:
            raise ValueError('Historical prediction hash mismatch')
        frame = pd.read_csv(pred,float_precision='round_trip')
        if list(frame.id)!=list(ids[test]) or not np.array_equal(frame.target,y[test]):
            raise ValueError('Historical predictions do not match official fold')
        p = frame.probability.to_numpy()
        cost = {k:meta[k] for k in ('fit_seconds','predict_seconds')}
        source = dict(path=pred.relative_to(spec.ROOT).as_posix(),sha256=spec.digest(pred))
    else:
        p, cost = fit(candidates[chosen],train,test)
    metrics = score(y[test],p)
    pred = folder/'predictions.csv.gz'
    pd.DataFrame(dict(id=ids[test],target=y[test],probability=p,hard=(p>.5).astype(int))).to_csv(
        pred,index=False,compression={'method':'gzip','mtime':0})
    spec.save(folder/'result.json',dict(protocol=args.protocol,model=args.model,seed=args.seed,fold=args.fold,
              selection='max inner BA, then AUC, then first candidate', selected=chosen,
              config=candidates[chosen], validation_ba=rank(chosen)[0],validation_auc=rank(chosen)[1],
              checkpoint_sha256=spec.WEIGHTS.get(name),source=source,
              vram_peak_bytes=torch.cuda.max_memory_allocated() if gpu else 0,
              predictions_sha256=spec.digest(pred),metrics=metrics,**cost))


def supervise(args):
    import psutil
    ids, _, y, _ = spec.inputs()
    spec.validate(spec.read(spec.SPLITS),ids,y)
    args.output.mkdir(parents=True,exist_ok=True)
    config = dict(split_sha256=spec.digest(spec.SPLITS),search=spec.SEARCH,seeds=list(spec.SEEDS),
                  files={p.name:spec.digest(p) for p in (Path(__file__),spec.HERE/'spec.py',
                         spec.HERE.parent/'classifier_comparison/run.py')},
                  versions={p:version(p) for p in ('numpy','pandas','scikit-learn','catboost','torch','tabicl','tabpfn')},
                  platform=platform.platform(),cpu=platform.processor(),cpu_count=os.cpu_count(),
                  gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],
                                     capture_output=True,text=True).stdout.strip() if shutil.which('nvidia-smi') else '')
    manifest = args.output/'manifest.json'
    if manifest.exists() and spec.read(manifest)!=config:
        raise ValueError('Run provenance changed; use another output directory')
    spec.save(manifest,config)
    models = tuple(m for m in spec.MODELS if m not in spec.WEIGHTS) if args.grouped_cpu else (
        (args.model,) if args.model else spec.MODELS)
    protocols = ('grouped',) if args.grouped_cpu else ((args.protocol,) if args.protocol else spec.PROTOCOLS)
    assignment = spec.ROOT/'issue3-shard.json'
    assigned_jobs = None
    if assignment.is_file() and args.deadline > time.time():
        settings = spec.read(assignment)
        owned = {'A': [(5910,4), *((5911,i) for i in range(4))],
                 'B': [(5911,4), *((5912,i) for i in range(5))]}
        if not args.grouped_cpu or settings['jobs']!=[list(job) for job in owned.get(settings['shard'],())] or not settings['jobs']:
            raise ValueError('Unexpected grouped CatBoost shard assignment')
        models = ('catboost_tuned',)
        assigned_jobs = {tuple(job) for job in settings['jobs']}
        print('GROUPED CATBOOST SHARD',settings['shard'],settings['jobs'],flush=True)
    env = dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg')
    for protocol in protocols:
        for model in models:
            for seed in spec.SEEDS:
                for fold in range(5):
                    if assigned_jobs is not None and (seed,fold) not in assigned_jobs:
                        continue
                    folder = args.output/protocol/model/str(seed)/f'fold_{fold}'
                    result = folder/'result.json'
                    if result.exists() and (folder/'resources.json').exists():
                        if spec.digest(folder/'predictions.csv.gz')!=spec.read(result)['predictions_sha256']:
                            raise ValueError('Corrupt resume prediction')
                        continue
                    remaining = args.deadline-time.time()-600
                    if remaining<60:
                        print('Deadline reserve reached',flush=True)
                        return
                    folder.mkdir(parents=True,exist_ok=True)
                    command = [sys.executable,__file__,'--worker','--output',str(args.output),
                               '--protocol',protocol,'--model',model,'--seed',str(seed),'--fold',str(fold)]
                    print('START',protocol,model,seed,fold,flush=True)
                    with (folder/'execution.log').open('a',encoding='utf-8') as log:
                        child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
                        start=time.monotonic()
                        peak=0
                        while child.poll() is None and time.monotonic()-start<min(remaining,1800):
                            try:
                                peak=max(peak,psutil.Process(child.pid).memory_info().rss)
                            except psutil.NoSuchProcess:
                                pass
                            time.sleep(1)
                        if child.poll() is None:
                            child.kill()
                            child.wait()
                    spec.save(folder/'resources.json',dict(exit_code=child.returncode,rss_peak_bytes=peak,
                              wall_seconds=time.monotonic()-start))
                    print('END',protocol,model,seed,fold,child.returncode,flush=True)
                    if child.returncode:
                        raise RuntimeError(f'Worker failed: {folder}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,default=0)
    parser.add_argument('--protocol',choices=spec.PROTOCOLS)
    parser.add_argument('--model',choices=spec.MODELS)
    parser.add_argument('--grouped-cpu',action='store_true',help='Run the four grouped CPU baselines only.')
    parser.add_argument('--seed',type=int,choices=spec.SEEDS)
    parser.add_argument('--fold',type=int,choices=range(5))
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    if args.grouped_cpu and (args.worker or args.protocol or args.model):
        parser.error('--grouped-cpu is a separate supervisor assignment')
    if args.worker:
        worker(args)
    else:
        supervise(args)
