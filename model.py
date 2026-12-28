"""Multiclass logistic regression (one-vs-rest) implemented from scratch.

Only numpy is required. If scikit-learn happens to be installed it is NOT
used automatically -- the from-scratch model is the point of this demo, so
results are identical with or without sklearn. (A guarded optional import
helper is provided for students who want to compare against sklearn
themselves; see README.md.)

Training: full-batch gradient descent on the binary cross-entropy loss with
L2 regularisation, one binary logistic-regression classifier per class.
Prediction: the class whose classifier gives the highest probability.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


class OneVsRestLogisticRegression:
    def __init__(self, learning_rate: float = 0.5, epochs: int = 600,
                 l2: float = 1e-3) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.classes_: list[str] = []
        self.weights_: np.ndarray | None = None  # (n_classes, n_features)
        self.bias_: np.ndarray | None = None     # (n_classes,)
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: list[str]) -> "OneVsRestLogisticRegression":
        X = np.asarray(X, dtype=float)
        self.classes_ = sorted(set(y))
        n, d = X.shape
        k = len(self.classes_)
        # One-hot targets, (n, k).
        Y = np.zeros((n, k))
        index = {c: i for i, c in enumerate(self.classes_)}
        for row, label in enumerate(y):
            Y[row, index[label]] = 1.0

        W = np.zeros((k, d))
        b = np.zeros(k)
        self.loss_history_ = []
        for _ in range(self.epochs):
            P = _sigmoid(X @ W.T + b)                    # (n, k)
            grad_W = (P - Y).T @ X / n + self.l2 * W     # (k, d)
            grad_b = (P - Y).mean(axis=0)                # (k,)
            W -= self.learning_rate * grad_W
            b -= self.learning_rate * grad_b
            eps = 1e-12
            loss = -np.mean(Y * np.log(P + eps) + (1 - Y) * np.log(1 - P + eps))
            loss += 0.5 * self.l2 * float(np.sum(W ** 2))
            self.loss_history_.append(float(loss))
        self.weights_ = W
        self.bias_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError("model is not fitted yet")
        return _sigmoid(np.asarray(X, dtype=float) @ self.weights_.T + self.bias_)

    def predict(self, X: np.ndarray) -> list[str]:
        proba = self.predict_proba(X)
        return [self.classes_[i] for i in np.argmax(proba, axis=1)]


def sklearn_available() -> bool:
    """Guarded optional-dependency check (sklearn is never required)."""
    try:
        import sklearn  # noqa: F401
    except Exception:
        return False
    return True
