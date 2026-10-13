"""A manually designed 13-node Bayesian network, implemented with NumPy.

Y is the root and a parent of every feature. Twelve regional ink densities
form four bent chains. Two manual structures are compared on a fixed
validation split; the mixed structure is used for the public classifier.
"""

import numpy as np


# Python slice boundaries (zero-based, right endpoint excluded).
ROW_EDGES = (4, 9, 14, 19, 24)
COL_EDGES = (4, 11, 17, 24)
DENSITY_THRESHOLDS = (0.05, 0.15, 0.30, 0.50)
FEATURE_NAMES = tuple(
    f"R{row + 1}_{side}" for row in range(4) for side in ("left", "center", "right")
)
# Zero-based feature indices. Every feature also has Y as a parent.
HORIZONTAL_PARENTS = (None, 0, 1, None, 3, 4, None, 6, 7, None, 9, 10)
# Four bent three-node chains: F1-F4-F5, F2-F3-F6, F7-F10-F11, F8-F9-F12.
MIXED_PARENTS = (None, None, 1, 0, 3, 2, None, None, 7, 6, 9, 8)
FEATURE_PARENTS = MIXED_PARENTS
N_STATES = 5


def _check_images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784).")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("X must contain numeric raw pixels.")
    if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 255):
        raise ValueError("X must contain finite raw pixels in [0, 255].")
    return X


def extract_features(X):
    """Map raw (n, 784) pixels to twelve semantic features in {0, ..., 4}.

    Use the central 20 x 20 region. A region's ink density is its mean
    grayscale intensity divided by 255. The fixed bins are [0,.05),
    [.05,.15), [.15,.30), [.30,.50), and [.50,1].
    """
    images = _check_images(X).reshape(-1, 28, 28)
    features = np.empty((len(images), 12), dtype=np.int64)
    for row in range(4):
        for col in range(3):
            region = images[
                :, ROW_EDGES[row] : ROW_EDGES[row + 1], COL_EDGES[col] : COL_EDGES[col + 1]
            ]
            density = region.mean(axis=(1, 2)) / 255.0
            features[:, 3 * row + col] = np.searchsorted(
                DENSITY_THRESHOLDS, density, side="right"
            )
    return features


class BayesNetClassifier:
    """Small Bayesian Network Protocol v1, with exactly 12 feature nodes."""

    feature_parents = FEATURE_PARENTS

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and strictly positive.")
        self.alpha = float(alpha)

    def fit(self, X, y):
        features = extract_features(X)
        y = np.asarray(y)
        if len(features) == 0 or y.shape != (len(features),):
            raise ValueError("Training requires nonempty X and matching 1D y.")
        if not np.isin(y, np.arange(10)).all():
            raise ValueError("Labels must be integers from 0 to 9.")
        y = y.astype(np.int64)
        self.classes_ = np.arange(10)
        self.class_count_ = np.bincount(y, minlength=10)
        self.class_log_prior_ = np.log(
            (self.class_count_ + self.alpha) / (len(y) + 10 * self.alpha)
        )
        self.cpts_ = []
        self.parent_counts_ = []
        for feature, parent in enumerate(self.feature_parents):
            if parent is None:
                # Dimensions: class, child state.
                indices = y * N_STATES + features[:, feature]
                counts = np.bincount(indices, minlength=10 * N_STATES).reshape(10, N_STATES)
            else:
                # Dimensions: class, feature-parent state, child state.
                indices = (y * N_STATES + features[:, parent]) * N_STATES + features[:, feature]
                counts = np.bincount(indices, minlength=10 * N_STATES**2).reshape(
                    10, N_STATES, N_STATES
                )
            parent_counts = counts.sum(axis=-1, keepdims=True)
            self.parent_counts_.append(parent_counts[..., 0])
            self.cpts_.append(
                (counts + self.alpha) / (parent_counts + N_STATES * self.alpha)
            )
        self._log_cpts = [np.log(cpt) for cpt in self.cpts_]
        return self

    def _joint_log_likelihood(self, X):
        if not hasattr(self, "cpts_"):
            raise RuntimeError("Call fit before prediction.")
        features = extract_features(X)
        scores = np.tile(self.class_log_prior_, (len(features), 1))
        for feature, parent in enumerate(self.feature_parents):
            if parent is None:
                scores += self._log_cpts[feature][:, features[:, feature]].T
            else:
                scores += self._log_cpts[feature][
                    :, features[:, parent], features[:, feature]
                ].T
        return scores

    def predict(self, X):
        return self._joint_log_likelihood(X).argmax(axis=1)

    def predict_proba(self, X):
        """Return normalized posterior probabilities, with columns 0 through 9."""
        scores = self._joint_log_likelihood(X)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
