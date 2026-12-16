"""Recompute outer metrics and audit nested model selection without training."""
import argparse
import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import spec

# The existing independent verifier shares no training imports.
_reference = importlib.util.spec_from_file_location('historical_verify', spec.HERE.parent/'classifier_comparison/verify.py')
reference = importlib.util.module_from_spec(_reference)
_reference.loader.exec_module(reference)
FIELDS, validate_frame = reference.FIELDS, reference.validate_frame


def constructor(source, name):
    """Read the exact constructor call without importing the training module."""
    tree = ast.parse(source.read_bytes())
    factory, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name=='factory')
    calls = [node for node in ast.walk(factory)
             if isinstance(node, ast.Call) and ast.unparse(node.func)==name]
    if len(calls)!=1:
        raise ValueError(f'Expected one {name} constructor in {source}')
    return ast.dump(calls[0])


def history():
    manifest = spec.read(spec.HISTORY/'manifest.json')
    if (manifest['features_sha256']!=spec.INPUTS[spec.FEATURES]
            or manifest['seeds']!=list(spec.SEEDS)
            or manifest['threshold']!=.5):
        raise ValueError('Historical feature/seed/threshold mismatch')
    for model in spec.FIXED:
        root = spec.HISTORY/model
        if model in spec.WEIGHTS and spec.read(root/'weights.json')['sha256']!=spec.WEIGHTS[model]:
            raise ValueError('Historical weight mismatch')
    inventory = spec.read(spec.HISTORY/'artifact_hashes.json')
    for name,digest in inventory.items():
        if spec.digest(spec.HISTORY/name)!=digest:
            raise ValueError(f'Historical artifact changed: {name}')
    # Freeze the exact two historical runner snapshots, including factory parameters.
    for name in ('provenance/run.py','tabpfn/provenance/run.py'):
        expected = spec.read(spec.HISTORY/'execution_sources.json')[
            'tabpfn' if name.startswith('tabpfn') else 'rf']['runner_sha256']
        if spec.digest(spec.HISTORY/name)!=expected:
            raise ValueError('Historical model source mismatch')
    now = spec.HERE.parent/'classifier_comparison/run.py'
    calls = ('RandomForestClassifier','CatBoostClassifier','TabICLClassifier',
             'TabPFNClassifier.create_default_for_version')
    for model, name in zip(spec.FIXED,calls,strict=True):
        old = spec.HISTORY/('tabpfn/provenance/run.py' if model=='tabpfn' else 'provenance/run.py')
        if constructor(now,name)!=constructor(old,name):
            raise ValueError(f'Historical estimator parameters differ: {model}')


def historical_versions():
    package_names = ('numpy','pandas','scikit-learn','catboost','torch','tabicl','tabpfn')
    first = spec.read(spec.HISTORY/'manifest.json')['packages']
    pf = spec.read(spec.HISTORY/'tabpfn/source_manifest.json')['packages']
    versions = {name:first[name] for name in package_names}
    if any(pf[name]!=version for name,version in versions.items()):
        raise ValueError('Historical package versions differ between model sources')
    return versions


def summarize(frame):
    by_seed = frame.groupby('seed').mean()
    by_fold = frame.groupby('fold').mean()
    return {metric+suffix:float(value) for metric in frame.columns
            for suffix,value in (('_mean',by_seed[metric].mean()),
                                 ('_seed_sd',by_seed[metric].std(ddof=1)),
                                 ('_fold_sd',by_fold[metric].std(ddof=1)))}


def verify(output, partial=False):
    ids,x,y,formulas = spec.inputs()
    labels = dict(zip(ids,y))
    splits = spec.read(spec.SPLITS)
    groups = spec.validate(splits,ids,y)
    history()
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        manifest = spec.read(manifest_path)
        if (manifest['split_sha256']!=spec.digest(spec.SPLITS) or manifest['search']!=spec.SEARCH
                or manifest['seeds']!=list(spec.SEEDS)
                or manifest['files']['run.py']!=spec.digest(spec.HERE.parent/'classifier_comparison/run.py')
                or manifest['versions']!=historical_versions()):
            raise ValueError('Run manifest differs from the fixed inputs or factory')
    elif not partial:
        raise ValueError('Missing run manifest')
    split_rows, rows = [], []
    for protocol in spec.PROTOCOLS:
        for fold,split in enumerate(splits['folds'][protocol]):
            outer_train=np.array(split['train'])
            inner = [(f'inner_{i}_{part}', indices) for i,val in enumerate(split['inner'])
                     for part,indices in [('train',outer_train[~np.isin(outer_train,val)]),('validation',val)]]
            for part,indices in [('train',split['train']),('test',split['test']),*inner]:
                split_rows.append(dict(protocol=protocol,fold=fold,part=part,n=len(indices),
                     metal=int(y[indices].sum()),nonmetal=int(len(indices)-y[indices].sum()),
                     metal_fraction=float(y[indices].mean()),groups=len(set(groups[indices]))))
            tst = split['test']
            for model in spec.MODELS:
                for seed in spec.SEEDS:
                    folder = output/protocol/model/str(seed)/f'fold_{fold}'
                    result = folder/'result.json'
                    if not result.exists() or not (folder/'resources.json').exists():
                        if partial:
                            continue
                        raise ValueError(f'Missing required outer result: {folder}')
                    item = spec.read(result)
                    resources = spec.read(folder/'resources.json')
                    if resources['exit_code']!=0 or (item['protocol'],item['model'],item['seed'],item['fold'])!=(protocol,model,seed,fold):
                        raise ValueError('Result metadata mismatch')
                    pred = folder/'predictions.csv.gz'
                    frame = pd.read_csv(pred,float_precision='round_trip')
                    if (spec.digest(pred)!=item['predictions_sha256']
                            or list(frame.columns)!=['id','target','probability','hard']
                            or not np.array_equal(frame.hard,(frame.probability>.5).astype(int))):
                        raise ValueError('Prediction file or decision threshold mismatch')
                    actual = validate_frame(frame.drop(columns='hard'),list(ids[tst]),labels)
                    if (actual['confusion']!=item['metrics']['confusion']
                            or any(not np.isfinite(item['metrics'][k])
                                   or abs(actual[k]-item['metrics'][k])>1e-12 for k in FIELDS)):
                        raise ValueError(f'Outer metric mismatch: {folder}')
                    name = model.removesuffix('_tuned')
                    configs = spec.SEARCH[name] if name!=model else [{}]
                    if item['checkpoint_sha256']!=spec.WEIGHTS.get(name):
                        raise ValueError('Checkpoint mismatch')
                    candidates = [spec.read(folder/f'candidate_{i:02d}.json') for i in range(len(configs))]
                    if [candidate['config'] for candidate in candidates]!=configs:
                        raise ValueError('Search space changed')
                    ranking = []
                    for i,c in enumerate(candidates):
                        vals = c['inner']
                        if (len(vals)!=3 or not all(0<=v[k]<=1 for v in vals for k in ('ba','auc'))
                                or not all(np.isfinite(v[k]) and v[k]>=0 for v in vals
                                           for k in ('fit_seconds','predict_seconds'))):
                            raise ValueError('Invalid inner scores')
                        ranking.append((float(np.mean([v['ba'] for v in vals])),
                                        float(np.mean([v['auc'] for v in vals])),-i))
                    ba,auc,key = max(ranking)
                    if (item['selected']!=-key or item['config']!=configs[-key]
                            or abs(ba-item['validation_ba'])>1e-12 or abs(auc-item['validation_auc'])>1e-12):
                        raise ValueError('Incorrect selection/refit configuration')
                    reused = protocol=='official' and model in spec.FIXED
                    if reused:
                        previous = spec.HISTORY/model/str(seed)/f'fold_{fold}'/'predictions.csv.gz'
                        original = pd.read_csv(previous,float_precision='round_trip')
                        if (item['source']['sha256']!=spec.digest(previous)
                                or not frame.drop(columns='hard').equals(original)):
                            raise ValueError('Official fixed prediction reuse mismatch')
                        historic = spec.read(previous.parent/'metrics.json')
                        if any(item[k]!=historic[k] for k in ('fit_seconds','predict_seconds')):
                            raise ValueError('Historical outer timing mismatch')
                    elif item['source'] is not None:
                        raise ValueError('Unexpected reused outer prediction')
                    if any(not np.isfinite(item[k]) or item[k]<0 for k in ('fit_seconds','predict_seconds')):
                        raise ValueError('Invalid outer timing')
                    rows.append(dict(protocol=protocol,model=model,seed=seed,fold=fold,
                        validation_ba=ba,validation_auc=auc,**{k:actual[k] for k in FIELDS},
                        fit_seconds=item['fit_seconds'],predict_seconds=item['predict_seconds'],
                        outer_reused=reused,
                        inner_seconds=sum(v['fit_seconds']+v['predict_seconds'] for c in candidates for v in c['inner']),
                        rss_peak_bytes=resources['rss_peak_bytes'],vram_peak_bytes=item['vram_peak_bytes']))
    pd.DataFrame(split_rows).to_csv(output/'split_audit.csv',index=False)
    data = pd.DataFrame(rows)
    data.to_csv(output/'verified_folds.csv',index=False)
    summary,pairs,paired_folds = [],[],[]
    frames = {}
    if len(data):
        for (protocol,model),frame in data.groupby(['protocol','model']):
            if len(frame)!=15:
                continue
            frame = frame.set_index(['seed','fold']).drop(columns=['protocol','model']).sort_index()
            frames[protocol,model]=frame
            summary.append(dict(protocol=protocol,model=model,seeds=3,folds=5,**summarize(frame)))
    for (protocol,model),frame in frames.items():
        for base in ('rf','rf_tuned','catboost_tuned'):
            if (protocol,base) not in frames:
                continue
            delta = frame[['ba','auc']]-frames[protocol,base][['ba','auc']]
            delta['ba'] *= 100
            delta = delta.rename(columns={'ba':'ba_pp'})
            pairs.append(dict(protocol=protocol,model=model,baseline=base,**summarize(delta)))
            paired_folds.extend(dict(protocol=protocol,model=model,baseline=base,seed=s,fold=f,
                                      **r.to_dict()) for (s,f),r in delta.iterrows())
    spec.save(output/'verified_summary.json',dict(verified_outer=len(rows),expected_outer=180,
              split_sha256=spec.digest(spec.SPLITS),unique_groups=len(set(groups)),
              duplicate_exact_formula_rows=len(formulas)-len(set(formulas)),
              results=summary,pairs=pairs))
    pd.DataFrame(summary).to_csv(output/'table1.csv',index=False)
    pd.DataFrame(pairs).to_csv(output/'paired_summary.csv',index=False)
    pd.DataFrame(paired_folds).to_csv(output/'paired_folds.csv',index=False)
    if summary:
        from report import report
        report(output,summary,pairs,paired_folds,data,len(rows))
    print(f'Verified {len(rows)}/180 outer results and {len(summary)}/12 complete model/protocol rows')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    verify(args.output,args.partial)
