"""Small e-means API and feature-block checks, separate from the material study."""

import unittest

import numpy as np
from sklearn.preprocessing import StandardScaler

from ablate_e_means import K, classifier, distances, fit_representation


class EmeansChecks(unittest.TestCase):
    def test_distance_block_has_one_column_per_center(self):
        x = np.zeros((2, 132))
        x[1, 0] = 1
        scaler = StandardScaler().fit(np.vstack([-np.ones(132), np.ones(132)]))
        centers = np.zeros((K, 132), dtype=np.float32)
        centers[1, 0] = 2
        d = distances(x, scaler, centers)
        self.assertEqual(d.shape, (2, K))
        np.testing.assert_allclose(d[:, :2], [[0, 4], [1, 1]])

    def test_cpu_fit_and_transform_use_frozen_training_scaler(self):
        x = np.random.default_rng(100).normal(size=(128, 132))
        scaler, centers = fit_representation(x, 5910)
        np.testing.assert_allclose(scaler.mean_, x.mean(axis=0), atol=1e-14)
        before = scaler.mean_.copy()
        d = distances(np.full((3, 132), 1000.0), scaler, centers)
        np.testing.assert_array_equal(before, scaler.mean_)
        self.assertEqual(centers.shape, (K, 132))
        self.assertTrue(np.isfinite(d).all())

    def test_rf_candidate_budget_and_invalid_schema(self):
        model = classifier(5910)
        self.assertEqual(model.n_estimators, 500)
        self.assertEqual(model.max_features, 11)
        with self.assertRaises(ValueError):
            fit_representation(np.ones((128, 131)), 5910)


if __name__ == "__main__":
    unittest.main()
