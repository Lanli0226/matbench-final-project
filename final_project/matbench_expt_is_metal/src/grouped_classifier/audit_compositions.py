"""Audit the frozen chemical grouping against the original formula strings."""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from pymatgen.core import Composition

import spec


def audit():
    ids, _, labels, formulas = spec.inputs()
    manifest = spec.read(spec.SPLITS)
    groups = spec.validate(manifest, ids, labels)
    comps = [Composition(formula, strict=True) for formula in formulas]
    # A diagnostic key only: 12 decimal places of element atomic fraction.
    fractions = [tuple(sorted((symbol,round(amount,12)) for symbol,amount in
                              obj.fractional_composition.get_el_amt_dict().items())) for obj in comps]
    symbols = [{str(element) for element in obj.elements} for obj in comps]
    for i, present in enumerate(symbols):
        if '-'.join(sorted(present)) != groups[i]:
            raise ValueError(f'Frozen group differs from the formula for {ids[i]}')
    duplicates = Counter(fractions)
    label_sets = {key:set() for key,count in duplicates.items() if count>1}
    for key,label in zip(fractions,labels):
        if key in label_sets:
            label_sets[key].add(int(label))
    rows = []
    for protocol,splits in manifest['folds'].items():
        for fold,split in enumerate(splits):
            train, test = split['train'],split['test']
            training_groups = {groups[i] for i in train}
            training_elements = set().union(*(symbols[i] for i in train))
            training_fractions = {fractions[i] for i in train}
            rows.append(dict(protocol=protocol,fold=fold,test_count=len(test),
                seen_element_set_rows=sum(groups[i] in training_groups for i in test),
                seen_fraction_rows=sum(fractions[i] in training_fractions for i in test),
                rows_with_unseen_element=sum(not symbols[i]<=training_elements for i in test)))
    return dict(formulas=len(formulas),pymatgen=version('pymatgen'),
                split_sha256=spec.digest(spec.SPLITS),source_sha256=spec.digest(spec.RAW),
                exact_duplicate_rows=len(formulas)-len(set(formulas)),
                shared_fraction_groups=len(label_sets),
                shared_fraction_rows=sum(duplicates[k] for k in label_sets),
                fraction_groups_with_label_conflict=sum(len(s)>1 for s in label_sets.values()),
                outer=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec.save(args.output,audit())
