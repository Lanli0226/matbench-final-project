"""Fixed RF / TabPFN outer-fold ablation, with immutable per-fold artifacts."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import spec

g=spec.grouped
MODELS=('rf','tabpfn')
# RF is CPU-only and fast; TabPFN needs a GPU, so it is split by protocol x seed (30 folds each).
SHARDS={'rf':dict(model='rf'),
        **{f'tabpfn-{p}-{s}':dict(model='tabpfn',protocol=p,seed=s) for p in g.PROTOCOLS for s in g.SEEDS}}


def jobs(protocol=None,model=None,group=None,seed=None):
    for p in (protocol,) if protocol else g.PROTOCOLS:
        for m in (model,) if model else MODELS:
            for grp in (group,) if group else tuple(spec.REMOVED):
                for s in (seed,) if seed else g.SEEDS:
                    for fold in range(5):
                        yield p,m,grp,s,fold


def worker(args):
    sys.path.insert(0,str(spec.HERE.parent/'classifier_comparison'))
    from run import factory,score
    ids,x,y,split,names,parsed=spec.identity()
    keep=spec.masks(parsed)[args.group]
    partition=split['folds'][args.protocol][args.fold]
    train,test=partition['train'],partition['test']
    directory=args.output/args.protocol/args.model/args.group/str(args.seed)/f'fold_{args.fold}'
    directory.mkdir(parents=True,exist_ok=True)
    prediction=directory/'predictions.csv.gz'
    model=factory(args.model,args.seed)
    if args.model=='tabpfn':
        import torch
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model.fit(x[np.ix_(train,keep)],y[train])
    fitted=time.perf_counter()
    p=model.predict_proba(x[np.ix_(test,keep)])[:,list(model.classes_).index(1)].astype(float)
    finished=time.perf_counter()
    if args.model=='tabpfn' and model.comparison_weights['sha256']!=g.WEIGHTS['tabpfn']:
        raise ValueError('TabPFN checkpoint changed')
    metrics=score(y[test],p)
    temporary=directory/'predictions.partial.gz'
    pd.DataFrame(dict(id=ids[test],target=y[test],probability=p,hard=(p>.5).astype(int))).to_csv(
        temporary,index=False,compression={'method':'gzip','mtime':0})
    temporary.replace(prediction)
    g.save(directory/'result.json',dict(protocol=args.protocol,model=args.model,group=args.group,
        seed=args.seed,fold=args.fold,kept=[names[i] for i in keep],
        predictions_sha256=g.digest(prediction),metrics=metrics,
        fit_seconds=fitted-start,predict_seconds=finished-fitted,
        vram_peak_bytes=torch.cuda.max_memory_allocated() if args.model=='tabpfn' else 0))


def supervise(args):
    import psutil
    ids,x,y,split,names,parsed=spec.identity()
    spec.masks(parsed)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=dict(split_sha256=g.digest(g.SPLITS),features_sha256=g.digest(g.FEATURES),
        groups={k:list(v) for k,v in spec.REMOVED.items()},dimensions=spec.DIMENSIONS,
        models=list(MODELS),seeds=list(g.SEEDS),
        source_sha256={p.name:g.digest(p) for p in (Path(__file__),spec.HERE/'spec.py',
                        spec.HERE.parent/'classifier_comparison/run.py')},
        versions={p:version(p) for p in ('numpy','pandas','scikit-learn','torch','tabpfn')},
        platform=platform.platform())
    path=args.output/'manifest.json'
    if path.exists() and g.read(path)!=manifest:
        raise ValueError('Existing output belongs to another environment or protocol')
    g.save(path,manifest)
    # Colab's kernel exports an inline matplotlib backend that the isolated uv environment lacks.
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg')
    for protocol,model,group,seed,fold in jobs(args.protocol,args.model,args.group,args.seed):
        directory=args.output/protocol/model/group/str(seed)/f'fold_{fold}'
        result=directory/'result.json'
        if result.exists() and (directory/'resources.json').exists():
            if g.digest(directory/'predictions.csv.gz')!=g.read(result)['predictions_sha256']:
                raise ValueError('Resume prediction hash mismatch')
            continue
        limit=min(1800,args.deadline-time.time()-600)
        if limit<60:
            print('Deadline reserve reached',flush=True)
            return
        directory.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(Path(__file__)),'--worker','--output',str(args.output),
             '--protocol',protocol,'--model',model,'--group',group,'--seed',str(seed),'--fold',str(fold)]
        print('START',protocol,model,group,seed,fold,flush=True)
        start=time.monotonic()
        peak=0
        with (directory/'execution.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            while child.poll() is None and time.monotonic()-start<limit:
                try:
                    peak=max(peak,psutil.Process(child.pid).memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(1)
            if child.poll() is None:
                child.kill()
                child.wait()
        g.save(directory/'resources.json',dict(exit_code=child.returncode,rss_peak_bytes=peak,
                                               wall_seconds=time.monotonic()-start))
        if child.returncode:
            raise RuntimeError(f'Worker failed: {directory}')
        print('END',protocol,model,group,seed,fold,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,default=0)
    parser.add_argument('--protocol',choices=g.PROTOCOLS)
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--group',choices=tuple(spec.REMOVED))
    parser.add_argument('--seed',type=int,choices=g.SEEDS)
    parser.add_argument('--fold',type=int,choices=range(5))
    parser.add_argument('--shard',choices=tuple(SHARDS),help='named filter set for one runtime')
    parser.add_argument('--list',action='store_true',help='print the scheduled jobs and exit')
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    if args.shard:
        if any(getattr(args,k) is not None for k in ('protocol','model','group','seed')):
            parser.error('--shard cannot be combined with protocol/model/group/seed filters')
        vars(args).update(SHARDS[args.shard])
    if args.list:
        planned=list(jobs(args.protocol,args.model,args.group,args.seed))
        print(len(planned),'jobs')
        for job in planned:
            print(*job)
    elif args.worker:
        if None in (args.protocol,args.model,args.group,args.seed,args.fold):
            parser.error('Worker requires protocol/model/group/seed/fold')
        worker(args)
    else:
        supervise(args)
