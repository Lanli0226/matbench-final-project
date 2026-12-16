"""Check the single-variable contract before the official ablation."""

import unittest

import numpy as np

from ablate_monotonic import BASELINE, FEATURE, make_model


class SingleVariableChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(BASELINE / "features.npz", allow_pickle=False) as bundle:
            cls.names = bundle["feature_names"].tolist()

    def test_only_one_parameter_and_one_feature_are_constrained(self):
        a = make_model(5910, self.names, False).get_params()
        b = make_model(5910, self.names, True).get_params()
        self.assertEqual({k for k in a if a[k] != b[k]}, {"monotonic_cst"})
        constraint = b["monotonic_cst"]
        self.assertEqual(len(constraint), 132)
        self.assertEqual(constraint[self.names.index(FEATURE)], -1)
        self.assertEqual(sum(v != 0 for v in constraint), 1)
        self.assertEqual(a["n_estimators"], 500)

    def test_changed_or_ambiguous_feature_schema_is_rejected(self):
        with self.assertRaises(ValueError):
            make_model(5910, self.names[:-1], True)
        renamed = ["unrecognized" if name == FEATURE else name for name in self.names]
        with self.assertRaises(ValueError):
            make_model(5910, renamed, True)


if __name__ == "__main__":
    unittest.main()
