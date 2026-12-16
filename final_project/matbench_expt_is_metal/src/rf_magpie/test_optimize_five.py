"""Meaningful boundary checks for the five-stage selection and control rules."""

import unittest

import numpy as np

from optimize_five import at_threshold, choose_threshold, correlation_subset, model_for


class FiveStageChecks(unittest.TestCase):
    def test_threshold_selection_and_conservative_tie_order(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(choose_threshold(y, [.2, .4, .45, .8])[0], .4)
        self.assertEqual(choose_threshold(y, [.1, .2, .8, .9])[0], .5)
        self.assertEqual(at_threshold(y, [.2, .4, .45, .8], .4)["roc_auc"], at_threshold(y, [.2, .4, .45, .8], .5)["roc_auc"])

    def test_pruning_removes_signed_duplicates_but_keeps_constants(self):
        rng = np.random.default_rng(100)
        a, independent = rng.normal(size=(2, 100))
        x = np.column_stack([a, 2*a, -a, independent, np.ones(100)])
        np.testing.assert_array_equal(correlation_subset(x), [0, 3, 4])
        with self.assertRaises(ValueError):
            correlation_subset(np.array([[np.nan, 1], [1, 2]]))

    def test_independent_single_variable_models(self):
        base = model_for(1, 5910)
        for stage, key, value in [(2, "min_samples_leaf", 5), (3, "max_features", 32)]:
            candidate = model_for(stage, 5910).get_params()
            self.assertEqual({k for k in candidate if candidate[k] != base.get_params()[k]}, {key})
            self.assertEqual(candidate[key], value)
        self.assertEqual(model_for(4, 5910).get_params(), base.get_params())
        extra = model_for(5, 5910)
        self.assertEqual(type(extra).__name__, "ExtraTreesClassifier")
        self.assertEqual(extra.get_params(), base.get_params())
        self.assertTrue(extra.bootstrap)


if __name__ == "__main__":
    unittest.main()
