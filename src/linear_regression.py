"""Pure-Python linear regression via batch gradient descent (no NumPy).

Model:
  ŷ = w · x + b

Loss (MSE):
  L = (1/n) Σ (ŷ_i − y_i)²

Updates each epoch:
  w ← w − lr * ∂L/∂w
  b ← b − lr * ∂L/∂b
"""

from __future__ import annotations


class LinearRegression:
    """Fit ŷ = w·x + b with MSE gradient descent on plain Python lists."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        n_epochs: int = 200,
        tolerance: float = 1e-6,
        seed: int | None = 42,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if n_epochs < 1:
            raise ValueError("n_epochs must be >= 1")

        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.tolerance = tolerance
        self.seed = seed

        self.weights: list[float] | None = None
        self.bias: float | None = None
        self.history_: list[float] = []
        self.n_epochs_: int = 0
        self.mse_: float | None = None
        self.r2_: float | None = None

    def _dot(self, a: list[float], b: list[float]) -> float:
        total = 0.0
        for i in range(len(a)):
            total += a[i] * b[i]
        return total

    def _predict_one(self, features: list[float], weights: list[float], bias: float) -> float:
        return self._dot(weights, features) + bias

    def _mse(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> float:
        n = len(targets)
        total = 0.0
        for i in range(n):
            err = self._predict_one(features[i], weights, bias) - targets[i]
            total += err * err
        return total / n

    def _r2(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> float:
        n = len(targets)
        mean_y = sum(targets) / n
        ss_tot = 0.0
        ss_res = 0.0
        for i in range(n):
            pred = self._predict_one(features[i], weights, bias)
            ss_res += (targets[i] - pred) ** 2
            ss_tot += (targets[i] - mean_y) ** 2
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - (ss_res / ss_tot)

    def _gradients(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> tuple[list[float], float]:
        """∂L/∂w and ∂L/∂b for MSE (batch average)."""
        n = len(targets)
        n_features = len(weights)
        grad_w = [0.0] * n_features
        grad_b = 0.0

        for i in range(n):
            err = self._predict_one(features[i], weights, bias) - targets[i]
            for j in range(n_features):
                grad_w[j] += (2.0 / n) * err * features[i][j]
            grad_b += (2.0 / n) * err

        return grad_w, grad_b

    def fit(
        self,
        features: list[list[float]],
        targets: list[float],
    ) -> "LinearRegression":
        if not features or not targets:
            raise ValueError("features and targets must be non-empty")
        if len(features) != len(targets):
            raise ValueError("features and targets must have the same length")

        n_features = len(features[0])
        for row in features:
            if len(row) != n_features:
                raise ValueError("all feature rows must have the same length")

        clean_x: list[list[float]] = [[float(v) for v in row] for row in features]
        clean_y: list[float] = [float(v) for v in targets]

        # zero init (deterministic; seed reserved for future random init)
        weights = [0.0] * n_features
        bias = 0.0
        self.history_ = []
        prev_loss = None

        for epoch in range(1, self.n_epochs + 1):
            grad_w, grad_b = self._gradients(clean_x, clean_y, weights, bias)
            for j in range(n_features):
                weights[j] -= self.learning_rate * grad_w[j]
            bias -= self.learning_rate * grad_b

            loss = self._mse(clean_x, clean_y, weights, bias)
            self.history_.append(loss)
            self.n_epochs_ = epoch

            if prev_loss is not None and abs(prev_loss - loss) < self.tolerance:
                break
            prev_loss = loss

        self.weights = weights
        self.bias = bias
        self.mse_ = float(loss)
        self.r2_ = float(self._r2(clean_x, clean_y, weights, bias))
        return self

    def predict(self, features: list[list[float]]) -> list[float]:
        if self.weights is None or self.bias is None:
            raise RuntimeError("Call fit() before predict()")

        preds: list[float] = []
        for row in features:
            clean = [float(v) for v in row]
            preds.append(self._predict_one(clean, self.weights, self.bias))
        return preds

    def score(self, features: list[list[float]], targets: list[float]) -> float:
        """R² on the given set (requires a fitted model)."""
        if self.weights is None or self.bias is None:
            raise RuntimeError("Call fit() before score()")
        clean_x = [[float(v) for v in row] for row in features]
        clean_y = [float(v) for v in targets]
        return self._r2(clean_x, clean_y, self.weights, self.bias)
