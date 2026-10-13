"""Small, independently computed checks for probability and protocol errors.

Run with: python -m unittest discover -s assignment2 -p test_models.py -v
"""

import unittest

import numpy as np

from bayes_net import (
    BayesNetClassifier, COL_EDGES, DENSITY_THRESHOLDS, FEATURE_PARENTS,
    N_STATES, ROW_EDGES, extract_features,
)
from main import evaluate, paired_outcomes
from naive_bayes import NaiveBayesClassifier
from structure_experiment import HorizontalBayesNet, MixedBayesNet, stratified_split


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((4, 784), dtype=np.uint8)
        self.X[1, 0] = 255
        self.X[2, :2] = 255
        self.X[3] = 255
        self.y = np.array([0, 0, 1, 1])

    def test_naive_bayes_counts_and_full_bernoulli_likelihood(self):
        model = NaiveBayesClassifier().fit(self.X, self.y)
        np.testing.assert_allclose(model.feature_prob_[0, :3], [0.5, 0.25, 0.25])
        np.testing.assert_allclose(model.feature_prob_[1, :3], [0.75, 0.75, 0.5])
        np.testing.assert_allclose(np.exp(model.class_log_prior_)[:2], [3 / 14, 3 / 14])
        manual = np.empty((4, 10))
        for sample in range(4):
            for digit in range(10):
                theta = model.feature_prob_[digit]
                likelihood = np.where(self.X[sample] > 128, theta, 1 - theta)
                manual[sample, digit] = model.class_log_prior_[digit] + np.log(likelihood).sum()
        np.testing.assert_allclose(model._joint_log_likelihood(self.X), manual, atol=1e-10)

    def test_naive_bayes_tiny_smoothing_preserves_finite_predictions(self):
        X = np.zeros((4, 784), dtype=np.uint8)
        X[2:] = 255
        y = np.array([0, 0, 1, 1])
        with np.errstate(divide="raise", invalid="raise"):
            model = NaiveBayesClassifier(alpha=1e-16).fit(X, y)
            scores = model._joint_log_likelihood(X)
            probabilities = model.predict_proba(X)
            predicted = model.predict(X)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal(predicted, y)

    def test_regions_and_discrete_bin_boundaries(self):
        # Set each non-overlapping region to a known mean intensity.
        images = np.zeros((1, 28, 28), dtype=float)
        intensities = [0, 0.05, 0.15, 0.30, 0.50, 1, 0.049, 0.149, 0.299, 0.499, 0.9, 0.01]
        for i, density in enumerate(intensities):
            row, col = divmod(i, 3)
            images[:, ROW_EDGES[row]:ROW_EDGES[row + 1], COL_EDGES[col]:COL_EDGES[col + 1]] = density * 255
        expected = np.searchsorted(DENSITY_THRESHOLDS, intensities, side="right")
        np.testing.assert_array_equal(extract_features(images.reshape(1, 784))[0], expected)
        # The excluded border must not alter the regional features.
        images[:, 0, :] = 255
        np.testing.assert_array_equal(extract_features(images.reshape(1, 784))[0], expected)

    def test_cpts_condition_on_parent_context_and_smooth_unseen_contexts(self):
        # Two classes with uneven, explicitly controlled parent/child states.
        states = np.zeros((6, 12), dtype=int)
        states[:, 0] = [0, 0, 0, 4, 4, 4]
        states[:, 3] = [0, 0, 4, 0, 4, 4]
        images = np.zeros((6, 28, 28), dtype=np.uint8)
        for i in range(12):
            row, col = divmod(i, 3)
            images[:, ROW_EDGES[row]:ROW_EDGES[row + 1], COL_EDGES[col]:COL_EDGES[col + 1]] = (states[:, i] * 255 // 4)[:, None, None]
        X = images.reshape(-1, 784)
        y = np.array([0, 0, 0, 0, 1, 1])
        model = BayesNetClassifier().fit(X, y)
        # Context Y=0,F1=0 occurs three times, with child counts [2,0,0,0,1].
        np.testing.assert_allclose(model.cpts_[3][0, 0], [3 / 8, 1 / 8, 1 / 8, 1 / 8, 2 / 8])
        np.testing.assert_allclose(model.cpts_[3][0, 2], np.full(5, 1 / 5))
        for cpt in model.cpts_:
            np.testing.assert_allclose(cpt.sum(axis=-1), 1)
            self.assertTrue(np.all(cpt > 0))
        # Independent scalar counting checks every factor used at inference.
        manual = np.zeros((6, 10))
        for sample in range(6):
            for digit in range(10):
                manual[sample, digit] = np.log(((y == digit).sum() + 1) / 16)
                for feature, parent in enumerate(FEATURE_PARENTS):
                    context = y == digit
                    if parent is not None:
                        context = context & (states[:, parent] == states[sample, parent])
                    count = (context & (states[:, feature] == states[sample, feature])).sum()
                    manual[sample, digit] += np.log((count + 1) / (context.sum() + N_STATES))
        np.testing.assert_allclose(model._joint_log_likelihood(X), manual)

    def test_protocol_posteriors_batch_invariance_and_empty_predictions(self):
        for model_class in (NaiveBayesClassifier, BayesNetClassifier):
            with self.subTest(model=model_class.__name__):
                model = model_class(alpha=0.5)
                self.assertIs(model.fit(self.X, self.y), model)
                probabilities = model.predict_proba(self.X)
                self.assertEqual(probabilities.shape, (4, 10))
                self.assertTrue(np.isfinite(probabilities).all())
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                np.testing.assert_array_equal(model.predict(self.X), probabilities.argmax(axis=1))
                single = np.concatenate([model.predict(row[None, :]) for row in self.X])
                np.testing.assert_array_equal(model.predict(self.X), single)
                self.assertEqual(model.predict(self.X[:0]).shape, (0,))
                self.assertEqual(model.predict_proba(self.X[:0]).shape, (0, 10))

    def test_predictions_across_2048_sample_batch_boundary(self):
        X = np.tile(self.X, (513, 1))
        for model_class in (NaiveBayesClassifier, BayesNetClassifier):
            model = model_class(alpha=0.5).fit(self.X, self.y)
            expected_labels = np.tile(model.predict(self.X), 513)
            expected_probabilities = np.tile(model.predict_proba(self.X), (513, 1))
            for size in (2047, 2048, 2049):
                with self.subTest(model=model_class.__name__, size=size):
                    np.testing.assert_array_equal(model.predict(X[:size]), expected_labels[:size])
                    np.testing.assert_allclose(
                        model.predict_proba(X[:size]), expected_probabilities[:size], atol=1e-12,
                    )

    def test_refit_replaces_previous_training_parameters(self):
        X_new = self.X[[3, 1, 0]]
        y_new = np.array([9, 7, 7])
        for model_class in (NaiveBayesClassifier, BayesNetClassifier):
            with self.subTest(model=model_class.__name__):
                model = model_class(alpha=0.5).fit(self.X, self.y)
                self.assertIs(model.fit(X_new, y_new), model)
                fresh = model_class(alpha=0.5).fit(X_new, y_new)
                np.testing.assert_array_equal(model.class_count_, np.bincount(y_new, minlength=10))
                np.testing.assert_allclose(model.class_log_prior_, fresh.class_log_prior_)
                if model_class is NaiveBayesClassifier:
                    np.testing.assert_array_equal(model.feature_count_, fresh.feature_count_)
                    np.testing.assert_allclose(model.feature_prob_, fresh.feature_prob_)
                else:
                    self.assertEqual(len(model.cpts_), 12)
                    for actual, expected in zip(model.cpts_, fresh.cpts_):
                        np.testing.assert_allclose(actual, expected)
                    for actual, expected in zip(model.parent_counts_, fresh.parent_counts_):
                        np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(model.predict(self.X), fresh.predict(self.X))
                np.testing.assert_allclose(model.predict_proba(self.X), fresh.predict_proba(self.X))

    def test_graph_constraints(self):
        self.assertTrue(6 <= len(FEATURE_PARENTS) <= 12)
        self.assertTrue(2 <= N_STATES <= 5)
        self.assertGreaterEqual(sum(parent is not None for parent in FEATURE_PARENTS), 2)
        for child, parent in enumerate(FEATURE_PARENTS):
            # Each node has Y plus at most one earlier feature: a DAG with indegree <= 2.
            self.assertTrue(parent is None or 0 <= parent < child)

    def test_structure_comparison_keeps_parameter_budget_and_local_edges(self):
        for model_class in (HorizontalBayesNet, MixedBayesNet):
            parents = model_class.feature_parents
            edges = [(parent, child) for child, parent in enumerate(parents) if parent is not None]
            self.assertEqual(len(parents), 12)
            self.assertEqual(len(edges), 8)
            self.assertEqual(sum(parent is None for parent in parents), 4)
            self.assertEqual(9 + sum(10 * (1 if parent is None else 5) * 4 for parent in parents), 1769)
            for parent, child in edges:
                self.assertLess(parent, child)
                self.assertEqual(abs(parent // 3 - child // 3) + abs(parent % 3 - child % 3), 1)
            vertical = sum(parent // 3 != child // 3 for parent, child in edges)
            self.assertEqual(vertical, 4 if model_class is MixedBayesNet else 0)

    def test_validation_split_is_stratified_disjoint_complete_and_repeatable(self):
        y = np.repeat(np.arange(10), [17, 13, 11, 19, 23, 29, 31, 37, 41, 43])
        train, validation = stratified_split(y, validation_size=53)
        self.assertEqual(len(validation), 53)
        self.assertEqual(len(np.intersect1d(train, validation)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([train, validation])), np.arange(len(y)))
        np.testing.assert_array_equal(np.bincount(y[validation]), [3, 3, 2, 4, 5, 6, 6, 7, 8, 9])
        repeated_train, repeated_validation = stratified_split(y, validation_size=53)
        np.testing.assert_array_equal(train, repeated_train)
        np.testing.assert_array_equal(validation, repeated_validation)

    def test_mixed_structure_matches_independent_scalar_probability_counts(self):
        states = np.random.default_rng(5).integers(0, 5, size=(8, 12))
        images = np.zeros((8, 28, 28), dtype=np.uint8)
        levels = np.array([0, 25, 50, 100, 200], dtype=np.uint8)
        for i in range(12):
            row, col = divmod(i, 3)
            images[:, ROW_EDGES[row]:ROW_EDGES[row + 1], COL_EDGES[col]:COL_EDGES[col + 1]] = levels[states[:, i], None, None]
        X = images.reshape(8, 784)
        y = np.array([0, 1, 1, 2, 2, 2, 3, 3])
        model = MixedBayesNet(alpha=0.5).fit(X, y)
        manual = np.empty((8, 10))
        for sample in range(8):
            for digit in range(10):
                score = np.log(((y == digit).sum() + 0.5) / 13)
                for feature, parent in enumerate(model.feature_parents):
                    context = y == digit
                    if parent is not None:
                        context &= states[:, parent] == states[sample, parent]
                    count = (context & (states[:, feature] == states[sample, feature])).sum()
                    score += np.log((count + 0.5) / (context.sum() + 2.5))
                manual[sample, digit] = score
        np.testing.assert_allclose(model._joint_log_likelihood(X), manual)

    def test_invalid_inputs_fail_clearly(self):
        for model_class in (NaiveBayesClassifier, BayesNetClassifier):
            for alpha in (0, -1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    model_class(alpha)
            with self.assertRaises(RuntimeError):
                model_class().predict(self.X)
            for bad_X in (np.zeros((4, 28, 28)), np.full((4, 784), np.nan), np.full((4, 784), 256)):
                with self.assertRaises(ValueError):
                    model_class().fit(bad_X, self.y)
            for bad_y in ([0, 1], [0, 0, 1, 10], [0, 0, 1, 1.5]):
                with self.assertRaises(ValueError):
                    model_class().fit(self.X, bad_y)

    def test_metrics_macro_average_and_confusion_orientation(self):
        result = evaluate(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
        np.testing.assert_array_equal(np.array(result["confusion_matrix"])[:2, :2], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_precision"], (1 + 2 / 3) / 10)
        self.assertAlmostEqual(result["macro_recall"], (0.5 + 1) / 10)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 10)
        self.assertEqual(
            paired_outcomes(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]), np.array([0, 1, 1, 0])),
            {"both_correct": 1, "corrected": 1, "regressed": 1, "both_wrong": 1, "net_correct_change": 0},
        )


if __name__ == "__main__":
    unittest.main()
