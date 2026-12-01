"""Multiple linear regression trained with hand-written batch gradient descent.

No sklearn estimator is used for learning: every weight update below is NumPy.
"""

from __future__ import annotations

import numpy as np


class MultipleLinearRegressionGD:
    """Linear regression: y_hat = X @ w + b, fitted by batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        iterations: int = 2000,
        snapshot_every: int = 40,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        if snapshot_every <= 0:
            raise ValueError("snapshot_every must be positive")

        self.learning_rate = float(learning_rate)
        self.iterations = int(iterations)
        self.snapshot_every = int(snapshot_every)

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights_ + self.bias_

    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        residuals = y_pred - y_true
        return float(np.mean(residuals**2))

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultipleLinearRegressionGD":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows")

        n_samples, n_features = X.shape
        self.n_samples_ = n_samples
        self.n_features_ = n_features

        # 1. Initialization: zero weights and zero bias.
        self.initial_weights_ = np.zeros(n_features, dtype=float)
        self.initial_bias_ = 0.0
        self.weights_ = self.initial_weights_.copy()
        self.bias_ = self.initial_bias_

        initial_predictions = self.predict(X)
        self.loss_history_ = [
            self.mean_squared_error(y, initial_predictions)
        ]
        self.snapshots_ = []

        # 2. Batch gradient descent.
        for iteration in range(1, self.iterations + 1):
            predictions = self.predict(X)
            residuals = predictions - y

            # 3. Gradients of MSE: dL/dw = (2/n) X^T (y_hat - y), dL/db = (2/n) sum(...)
            weight_gradients = (2.0 / n_samples) * (X.T @ residuals)
            bias_gradient = (2.0 / n_samples) * float(np.sum(residuals))

            weights_before = self.weights_.copy()
            bias_before = self.bias_

            # 4. Parameter updates: theta <- theta - alpha * gradient.
            self.weights_ = weights_before - self.learning_rate * weight_gradients
            self.bias_ = bias_before - self.learning_rate * bias_gradient

            self.loss_history_.append(
                self.mean_squared_error(y, self.predict(X))
            )
            self.gradient_norm_ = float(
                np.sqrt(np.sum(weight_gradients**2) + bias_gradient**2)
            )

            if iteration % self.snapshot_every == 0 or iteration == self.iterations:
                self.snapshots_.append(
                    {
                        "iteration": iteration,
                        "loss_before": float(self.loss_history_[iteration - 1]),
                        "loss_after": float(self.loss_history_[iteration]),
                        "weights_before": weights_before.tolist(),
                        "bias_before": float(bias_before),
                        "gradients": weight_gradients.tolist(),
                        "gradient_bias": float(bias_gradient),
                        "weights_after": self.weights_.tolist(),
                        "bias_after": float(self.bias_),
                    }
                )

        return self


def original_scale_parameters(
    weights: np.ndarray,
    bias: float,
    numeric_means: np.ndarray,
    numeric_scales: np.ndarray,
    numeric_count: int,
) -> tuple[float, np.ndarray]:
    """Convert standardized-space weights back to raw unit coefficients.

    Numeric features are fed to the model as x_scaled = (x - mean) / scale,
    while one-hot columns are fed as 0/1 values. Substituting the numeric
    transform into y = b + sum(w_j * x_j) gives:

        coefficient_j = w_j / scale_j       (numeric features)
        coefficient_j = w_j                 (one-hot features)
        intercept = b - sum(w_j * mean_j / scale_j)   (numeric features)
    """
    weights = np.asarray(weights, dtype=float)
    means = np.asarray(numeric_means, dtype=float)
    scales = np.asarray(numeric_scales, dtype=float)

    coefficients = weights.copy()
    coefficients[:numeric_count] = weights[:numeric_count] / scales
    intercept = float(
        bias
        - np.sum(weights[:numeric_count] * means / scales)
    )
    return intercept, coefficients
