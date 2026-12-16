"""Independently validate saved probabilities and paired feature-removal deltas."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score,brier_score_loss,roc_auc_score

import spec
g=spec.grouped


def verify(output,partial=False):
    ids,x,y,split,names,parsed=spec.identity()
    keep=spec.masks(parsed)
    manifest=g.read(output/'manifest.json')
    if (manifest['split_sha256']!=g.digest(g.SPLITS) or manifest['features_sha256']!=g.digest(g.FEATURES)
            or manifest['groups']!={k:list(v) for k,v in spec.REMOVED.items()}
            or manifest['dimensions']!=spec.DIMENSIONS or manifest['seeds']!=list(g.SEEDS)):
        raise ValueError('Manifest differs from frozen input or representation')
    rows=[]
    for protocol in g.PROTOCOLS:
        for model in ('rf','tabpfn'):
            for group in spec.REMOVED:
                for seed in g.SEEDS:
                    for fold in range(5):
                        d=output/protocol/model/group/str(seed)/f'fold_{fold}'
                        if not (d/'result.json').exists() or not (d/'resources.json').exists():
                            if partial:
                                continue
                            raise ValueError(f'Missing result: {d}')
                        item=g.read(d/'result.json')
                        if ((item['protocol'],item['model'],item['group'],item['seed'],item['fold'])
                                !=(protocol,model,group,seed,fold)
                                or g.read(d/'resources.json')['exit_code']!=0
                                or item['kept']!=[names[i] for i in keep[group]]):
                            raise ValueError(f'Metadata mismatch: {d}')
                        pred=d/'predictions.csv.gz'
                        if g.digest(pred)!=item['predictions_sha256']:
                            raise ValueError(f'Prediction hash mismatch: {d}')
                        frame=pd.read_csv(pred,float_precision='round_trip')
                        test=split['folds'][protocol][fold]['test']
                        p=frame.probability.to_numpy()
                        if (list(frame.columns)!=['id','target','probability','hard']
                                or list(frame.id)!=ids[test].tolist() or frame.id.duplicated().any()
                                or not np.array_equal(frame.target,y[test]) or not np.isfinite(p).all()
                                or np.any((p<0)|(p>1)) or not np.array_equal(frame.hard,(p>.5).astype(int))):
                            raise ValueError(f'Invalid aligned predictions: {d}')
                        scores=dict(ba=balanced_accuracy_score(y[test],p>.5),
                                    auc=roc_auc_score(y[test],p),brier=brier_score_loss(y[test],p))
                        if any(not np.isfinite(item['metrics'][k]) or abs(v-item['metrics'][k])>1e-12
                               for k,v in scores.items()):
                            raise ValueError(f'Metric mismatch: {d}')
                        rows.append(dict(protocol=protocol,model=model,group=group,seed=seed,fold=fold,
                                         features=len(keep[group]),**scores))
    data=pd.DataFrame(rows)
    data.to_csv(output/'verified_folds.csv',index=False)
    results=[]
    if len(data):
        for (protocol,model,group),frame in data.groupby(['protocol','model','group']):
            if len(frame)!=15:
                continue
            indexed=frame.set_index(['seed','fold']).sort_index()
            entry=dict(protocol=protocol,model=model,group=group,features=spec.DIMENSIONS[group],seeds=3,folds=5)
            for metric in ('ba','auc','brier'):
                seed_mean=indexed[metric].groupby('seed').mean()
                fold_mean=indexed[metric].groupby('fold').mean()
                entry.update({metric+'_mean':float(seed_mean.mean()),metric+'_seed_sd':float(seed_mean.std(ddof=1)),
                              metric+'_fold_sd':float(fold_mean.std(ddof=1))})
            baseline=data[(data.protocol==protocol)&(data.model==model)&(data.group=='A')]
            if len(baseline)==15:
                base=baseline.set_index(['seed','fold']).sort_index()
                for metric in ('ba','auc','brier'):
                    delta=indexed[metric]-base[metric]
                    if metric=='ba':
                        delta=100*delta
                    entry.update({metric+'_delta_mean':float(delta.groupby('seed').mean().mean()),
                                  metric+'_delta_seed_sd':float(delta.groupby('seed').mean().std(ddof=1)),
                                  metric+'_delta_fold_sd':float(delta.groupby('fold').mean().std(ddof=1))})
            results.append(entry)
    pd.DataFrame(results).to_csv(output/'table2.csv',index=False)
    g.save(output/'verified_summary.json',dict(verified_outer=len(rows),expected_outer=360,results=results))
    print(f'Verified {len(rows)}/360 outer folds; {len(results)}/24 complete groups')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    verify(args.output,args.partial)
