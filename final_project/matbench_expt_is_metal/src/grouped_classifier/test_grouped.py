"""Read-only checks for the fixed manifest and all reusable historical folds."""
import unittest

import numpy as np
import pandas as pd

import spec
import verify


class GroupedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, _, cls.y, _ = spec.inputs()
        cls.splits = spec.read(spec.SPLITS)

    def test_frozen_manifest(self):
        groups = spec.validate(self.splits,self.ids,self.y)
        self.assertEqual(len(set(groups)),3894)
        outer = self.splits['folds']['grouped'][0]
        groups = groups.copy()
        groups[outer['test'][0]] = groups[outer['train'][0]]
        with self.assertRaisesRegex(ValueError,'Element-set leakage'):
            spec.check_partition(outer['train'],outer['test'],range(len(self.y)),self.y,groups)

    def test_search_includes_fixed(self):
        for name in spec.SEARCH:
            candidates = spec.SEARCH[name]
            self.assertEqual(len(candidates),12)
            self.assertEqual(len({tuple(c.items()) for c in candidates}),12)
        self.assertEqual(spec.SEARCH['rf'][0],dict(max_features=11,min_samples_leaf=1,max_depth=None))
        self.assertEqual(spec.SEARCH['catboost'][0],dict(depth=6,learning_rate=.03,l2_leaf_reg=5))

    def test_historical_outer_reuse(self):
        verify.history()
        labels = dict(zip(self.ids,self.y))
        for model in spec.FIXED:
            for seed in spec.SEEDS:
                for i,fold in enumerate(self.splits['folds']['official']):
                    path = spec.HISTORY/model/str(seed)/f'fold_{i}'
                    pred = pd.read_csv(path/'predictions.csv.gz',float_precision='round_trip')
                    actual = verify.validate_frame(pred,list(self.ids[fold['test']]),labels)
                    expected = spec.read(path/'metrics.json')
                    self.assertEqual(actual['confusion'],expected['confusion'])
                    for k in verify.FIELDS:
                        tolerance = np.finfo(np.float32).eps if k=='brier' else 1e-12
                        self.assertLessEqual(abs(actual[k]-expected[k]),tolerance,(path,k))


if __name__=='__main__':
    unittest.main()
