"""Small trust-boundary and estimator checks; no official labels are used."""

import unittest

import numpy as np

from run import check_features, estimator, metrics


class ReproductionChecks(unittest.TestCase):
    def test_nonfinite_and_wrong_shape_are_rejected(self):
        x = np.ones((4, 132))
        check_features(x, 4)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            check_features(x, 4)
        with self.assertRaises(ValueError):
            check_features(np.ones((4, 131)), 4)

    def test_probability_threshold_and_validation(self):
        result = metrics(np.array([0, 1, 0, 1]), np.array([0, 1, .5, .51]))
        self.assertEqual(result["balanced_accuracy"], 1)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])
        for p in [[-1, .2], [np.nan, .2], [0, np.inf]]:
            with self.assertRaises(ValueError):
                metrics(np.array([0, 1]), p)

    def test_fixed_rf_is_repeatable(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(40, 4))
        y = x[:, 0] > 0
        a, b = estimator(5910), estimator(5910)
        a.fit(x[:30], y[:30])
        b.fit(x[:30], y[:30])
        p = a.predict_proba(x[30:])[:, 1]
        np.testing.assert_array_equal(p, b.predict_proba(x[30:])[:, 1])
        np.testing.assert_array_equal(a.predict(x[30:]), p > .5)
        self.assertEqual(len(a.estimators_), 500)


if __name__ == "__main__":
    unittest.main()
