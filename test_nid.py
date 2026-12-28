"""Stdlib unittest checks. Run:  python3 -m unittest test_nid -v"""

import unittest

import numpy as np

from features import FEATURE_NAMES, Standardizer, extract
from main import run_once, stratified_split
from metrics import classification_report, confusion_matrix
from traffic_generator import CLASSES, generate_dataset


class TestGenerator(unittest.TestCase):
    def test_balanced_and_labelled_synthetic(self):
        rows = generate_dataset(n_per_class=50, seed=3)
        self.assertEqual(len(rows), 200)
        for cls in CLASSES:
            self.assertEqual(sum(r["label"] == cls for r in rows), 50)
        self.assertTrue(all(r["synthetic"] is True for r in rows))

    def test_same_seed_same_data(self):
        a = generate_dataset(n_per_class=20, seed=9)
        b = generate_dataset(n_per_class=20, seed=9)
        self.assertEqual(a, b)


class TestFeaturesAndSplit(unittest.TestCase):
    def test_feature_shape_and_finite(self):
        rows = generate_dataset(n_per_class=30, seed=5)
        X = extract(rows)
        self.assertEqual(X.shape, (120, len(FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(X)))

    def test_stratified_split_keeps_proportions(self):
        rows = generate_dataset(n_per_class=100, seed=5)
        train, test = stratified_split(rows, 0.25, seed=5)
        self.assertEqual((len(train), len(test)), (300, 100))
        for cls in CLASSES:
            self.assertEqual(sum(r["label"] == cls for r in test), 25)

    def test_standardizer_uses_train_statistics(self):
        X = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
        scaled = Standardizer().fit_transform(X)
        self.assertAlmostEqual(float(scaled[:, 0].mean()), 0.0, places=9)
        self.assertTrue(np.all(scaled[:, 1] == 0.0))  # constant column


class TestMetrics(unittest.TestCase):
    def test_known_values(self):
        y_true = ["a", "a", "b", "b"]
        y_pred = ["a", "b", "b", "b"]
        self.assertEqual(confusion_matrix(y_true, y_pred, ["a", "b"]),
                         [[1, 1], [0, 2]])
        report = classification_report(y_true, y_pred, ["a", "b"])
        self.assertAlmostEqual(report["accuracy"], 0.75)
        self.assertAlmostEqual(report["per_class"]["a"]["precision"], 1.0)
        self.assertAlmostEqual(report["per_class"]["a"]["recall"], 0.5)
        self.assertAlmostEqual(report["per_class"]["b"]["precision"], 2 / 3)


class TestEndToEnd(unittest.TestCase):
    def test_pipeline_learns_synthetic_task(self):
        # Small/fast run; on synthetic data the model should beat chance
        # (0.25) by a wide margin. This asserts the pipeline learns, not
        # any real-world performance claim.
        report = run_once(seed=11, n_per_class=200, epochs=300)
        self.assertGreater(report["accuracy"], 0.70)
        self.assertEqual(report["n_test"], 200)


if __name__ == "__main__":
    unittest.main()
