"""Frozen, composition-only feature ablation definitions for issue #4."""
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
TASK=HERE.parents[1]
module=importlib.util.spec_from_file_location('grouped_classifier_spec',HERE.parent/'grouped_classifier/spec.py')
grouped=importlib.util.module_from_spec(module)
module.loader.exec_module(grouped)

REMOVED={
    'A': (),
    'B': ('Electronegativity',),
    'C': ('NsValence','NpValence','NdValence','NfValence','NValence'),
    'D': ('NsUnfilled','NpUnfilled','NdUnfilled','NfUnfilled','NUnfilled'),
    'E': ('Number','MendeleevNumber','AtomicWeight','Row','Column'),
    'F': ('CovalentRadius','GSvolume_pa'),
}
DIMENSIONS={'A':132,'B':126,'C':102,'D':102,'E':102,'F':120}
MEANING={
    'B':'electronegativity',
    'C':'valence-electron filling, including total',
    'D':'unfilled orbitals, including total',
    'E':'periodic-table position, including atomic weight as an atomic-number proxy',
    'F':'atomic size and elemental ground-state volume',
}
STATISTICS=('minimum','maximum','range','mean','avg_dev','mode')


def identity():
    ids,x,y,_=grouped.inputs()
    split=grouped.read(grouped.SPLITS)
    if grouped.digest(grouped.SPLITS)!='93a0a89401136becb19af0e33d90f6043d7cc16be26606ff74787c91b530dc2b':
        raise ValueError('Issue #3 split identity changed')
    grouped.validate(split,ids,y)
    with np.load(grouped.FEATURES,allow_pickle=False) as a:
        names=a['feature_names'].tolist()
    if len(names)!=132 or len(set(names))!=132:
        raise ValueError('Feature schema changed')
    parsed=[]
    for name in names:
        parts=name.split(' ')
        if len(parts)!=3 or parts[0]!='MagpieData' or parts[1] not in STATISTICS:
            raise ValueError(f'Unexpected feature name: {name}')
        parsed.append((parts[1],parts[2]))
    for properties in REMOVED.values():
        for prop in properties:
            if {stat for stat,key in parsed if key==prop}!=set(STATISTICS):
                raise ValueError(f'Property does not have six statistics: {prop}')
    return ids,x,y,split,names,parsed


def masks(parsed):
    result={}
    for group,properties in REMOVED.items():
        keep=np.array([i for i,(_,prop) in enumerate(parsed) if prop not in properties],dtype=int)
        if len(keep)!=DIMENSIONS[group] or len(keep)<11:
            raise ValueError(f'Unexpected dimension for {group}')
        result[group]=keep
    return result


def describe(output):
    ids,x,y,split,names,parsed=identity()
    keep=masks(parsed)
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i,(stat,prop) in enumerate(parsed):
        groups=[g for g,props in REMOVED.items() if prop in props]
        rows.append(dict(index=i,feature=names[i],property=prop,statistic=stat,
                         groups=';'.join(groups),meaning=';'.join(MEANING[g] for g in groups) or 'other original Magpie property'))
    with (output/'feature_group_map.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    definitions={}
    for group,index in keep.items():
        matrix=np.ascontiguousarray(x[:,index],dtype='<f8')
        definitions[group]=dict(removed=list(REMOVED[group]),kept=[names[i] for i in index],
                                removed_columns=[n for i,n in enumerate(names) if i not in set(index)],
                                shape=list(matrix.shape),matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest())
    grouped.save(output/'representations.json',definitions)
    print({g:d['shape'][1] for g,d in definitions.items()})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    describe(parser.parse_args().output)
