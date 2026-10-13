"""Bernoulli naive Bayes implemented directly with NumPy.

The public input is always raw MNIST pixels in [0, 255]. Each pixel is
binarized with ``pixel > 128``; both foreground and background contribute
to the likelihood. This module can be imported independently.
"""

import numpy as np


def _check_images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784).")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("X must contain numeric raw pixels.")
    if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 255):
        raise ValueError("X must contain finite raw pixels in [0, 255].")
    return X


class NaiveBayesClassifier:
    """Naive Bayes Protocol v1; classes are always ordered 0 through 9."""

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and strictly positive.")
        self.alpha = float(alpha)

    def fit(self, X, y):
        X = _check_images(X)
        y = np.asarray(y)
        if len(X) == 0 or y.shape != (len(X),):
            raise ValueError("Training requires nonempty X and matching 1D y.")
        if not np.isin(y, np.arange(10)).all():
            raise ValueError("Labels must be integers from 0 to 9.")
        y = y.astype(np.int64)
        self.classes_ = np.arange(10)
        self.class_count_ = np.bincount(y, minlength=10)
        binary = X > 128
        self.feature_count_ = np.array(
            [binary[y == digit].sum(axis=0) for digit in self.classes_]
        )
        self.feature_prob_ = (self.feature_count_ + self.alpha) / (
            self.class_count_[:, None] + 2 * self.alpha
        )
        self.class_log_prior_ = np.log(
            (self.class_count_ + self.alpha) / (len(y) + 10 * self.alpha)
        )
        # Count each state directly: 1 - feature_prob_ may round to zero for tiny alpha.
        log_denominator = np.log(self.class_count_[:, None] + 2 * self.alpha)
        log_foreground = np.log(self.feature_count_ + self.alpha) - log_denominator
        log_background = np.log(
            self.class_count_[:, None] - self.feature_count_ + self.alpha
        ) - log_denominator
        self._log_odds = log_foreground - log_background
        self._log_offset = self.class_log_prior_ + log_background.sum(axis=1)
        return self

    def _joint_log_likelihood(self, X):
        if not hasattr(self, "feature_prob_"):
            raise RuntimeError("Call fit before prediction.")
        X = _check_images(X)
        scores = np.empty((len(X), 10), dtype=np.float64)
        # Batching bounds temporary memory without changing the probabilities.
        for start in range(0, len(X), 2048):
            binary = (X[start : start + 2048] > 128).astype(np.float64)
            scores[start : start + 2048] = binary @ self._log_odds.T + self._log_offset
        return scores

    def predict(self, X):
        return self._joint_log_likelihood(X).argmax(axis=1)

    def predict_proba(self, X):
        """Return normalized posterior probabilities, with columns 0 through 9."""
        scores = self._joint_log_likelihood(X)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
