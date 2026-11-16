"""Pure Python list များဖြင့် Linear Regression (NumPy / PyTorch မသုံး)။

မော်ဒယ် —
  prediction = weight · feature + bias

Loss (MSE) —
  loss = (1/sample_count) Σ (prediction_i − target_i)²

epoch တိုင်း အပ်ဒိတ် —
  weights ← weights − learning_rate * ∂loss/∂weights
  bias    ← bias    − learning_rate * ∂loss/∂bias

Batch gradient descent —
  ဒေတာအားလုံးကို တစ်ခါတည်း သုံးပြီး gradient တွက် (SGD မဟုတ်)။
"""

from __future__ import annotations


class LinearRegression:
    """prediction = weight·feature + bias ကို MSE gradient descent ဖြင့် သင်ယူသည်။"""

    def __init__(
        self,
        learning_rate: float = 0.05,
        n_epochs: int = 200,
        tolerance: float = 1e-6,
        seed: int | None = 42,
    ) -> None:
        # constructor parameters
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if n_epochs < 1:
            raise ValueError("n_epochs must be >= 1")

        self.learning_rate = learning_rate  # ခြေလှမ်းအရွယ်
        self.n_epochs = n_epochs  # epoch အများဆုံး
        self.tolerance = tolerance  # loss မပြောင်းသလောက်ရင် ရပ်
        self.seed = seed  # အနာဂတ် random init အတွက် သိမ်း

        # fit() ပြီးမှ ပြည့်မည်
        self.weights: list[float] | None = None  # သင်ယူပြီး weights
        self.bias: float | None = None  # သင်ယူပြီး bias
        self.history_: list[float] = []  # epoch တိုင်း၏ MSE
        self.n_epochs_: int = 0  # အမှန်တကယ် လုပ်ခဲ့သော epoch
        self.mse_: float | None = None  # နောက်ဆုံး MSE
        self.r2_: float | None = None  # နောက်ဆုံး R² (1 = ပြီးပြည့်)

    def _dot_product(self, vector_a: list[float], vector_b: list[float]) -> float:
        """Dot product — a₀b₀ + a₁b₁ + …။"""
        total = 0.0
        for element_index in range(len(vector_a)):
            total += vector_a[element_index] * vector_b[element_index]
        return total

    def _predict_one(
        self,
        feature_vector: list[float],
        weights: list[float],
        bias: float,
    ) -> float:
        """အမှတ်တစ်ခုအတွက် prediction = weight·feature + bias။"""
        return self._dot_product(weights, feature_vector) + bias

    def _mean_squared_error(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> float:
        """Mean Squared Error — အမှား² ၏ ပျမ်းမျှ။"""
        sample_count = len(targets)
        total_squared_error = 0.0
        for sample_index in range(sample_count):
            prediction_error = (
                self._predict_one(features[sample_index], weights, bias)
                - targets[sample_index]
            )
            total_squared_error += prediction_error * prediction_error
        return total_squared_error / sample_count

    def _r_squared(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> float:
        """R² = 1 − residual_sum_of_squares / total_sum_of_squares။

        1.0 နီး → မျဉ်းက ဒေတာကို ကောင်းကောင်း ဖော်ပြ
        0.0 နီး → mean target ခန့်မှန်းသလောက်သာ
        """
        sample_count = len(targets)
        mean_target = sum(targets) / sample_count
        total_sum_of_squares = 0.0  # စုစုပေါင်း ကွဲပြားမှု (mean မှ)
        residual_sum_of_squares = 0.0  # ကျန်အမှား (prediction မှ)
        for sample_index in range(sample_count):
            prediction = self._predict_one(features[sample_index], weights, bias)
            residual_sum_of_squares += (targets[sample_index] - prediction) ** 2
            total_sum_of_squares += (targets[sample_index] - mean_target) ** 2
        if total_sum_of_squares == 0.0:
            return 1.0 if residual_sum_of_squares == 0.0 else 0.0
        return 1.0 - (residual_sum_of_squares / total_sum_of_squares)

    def _gradients(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> tuple[list[float], float]:
        """MSE အတွက် ∂loss/∂weights နှင့် ∂loss/∂bias (batch ပျမ်းမျှ)။

        ∂loss/∂weight_j = (2/sample_count) Σ (prediction − target) * feature_j
        ∂loss/∂bias     = (2/sample_count) Σ (prediction − target)
        """
        sample_count = len(targets)
        n_features = len(weights)
        weight_gradients = [0.0] * n_features
        bias_gradient = 0.0

        for sample_index in range(sample_count):
            # prediction − target = အမှား (အပေါင်း = ခန့်မှန်းပိုများ)
            prediction_error = (
                self._predict_one(features[sample_index], weights, bias)
                - targets[sample_index]
            )
            for feature_index in range(n_features):
                weight_gradients[feature_index] += (
                    (2.0 / sample_count)
                    * prediction_error
                    * features[sample_index][feature_index]
                )
            bias_gradient += (2.0 / sample_count) * prediction_error

        return weight_gradients, bias_gradient

    def fit(
        self,
        features: list[list[float]],
        targets: list[float],
    ) -> "LinearRegression":
        """features/targets ပေါ်တွင် gradient descent ထပ်လုပ်ပြီး weights, bias သိမ်းသည်။"""
        if not features or not targets:
            raise ValueError("features and targets must be non-empty")
        if len(features) != len(targets):
            raise ValueError("features and targets must have the same length")

        n_features = len(features[0])
        for feature_row in features:
            if len(feature_row) != n_features:
                raise ValueError("all feature rows must have the same length")

        # float list အဖြစ် ကော်ပီယူ
        cleaned_features: list[list[float]] = [
            [float(value) for value in feature_row] for feature_row in features
        ]
        cleaned_targets: list[float] = [float(value) for value in targets]

        # သုညမှ စတင် (deterministic)
        weights = [0.0] * n_features
        bias = 0.0
        self.history_ = []
        previous_loss = None
        loss = 0.0

        for epoch in range(1, self.n_epochs + 1):
            # ၁) gradient တွက်
            weight_gradients, bias_gradient = self._gradients(
                cleaned_features, cleaned_targets, weights, bias
            )
            # ၂) ဆင်းသက်သော ဦးတည်သို့ ရွှေ့ (minus learning_rate * gradient)
            for feature_index in range(n_features):
                weights[feature_index] -= (
                    self.learning_rate * weight_gradients[feature_index]
                )
            bias -= self.learning_rate * bias_gradient

            # ၃) loss မှတ်၊ early stop စစ်
            loss = self._mean_squared_error(
                cleaned_features, cleaned_targets, weights, bias
            )
            self.history_.append(loss)
            self.n_epochs_ = epoch

            if previous_loss is not None and abs(previous_loss - loss) < self.tolerance:
                break  # loss မပြောင်းတော့ → ရပ်
            previous_loss = loss

        self.weights = weights
        self.bias = bias
        self.mse_ = float(loss)
        self.r2_ = float(
            self._r_squared(cleaned_features, cleaned_targets, weights, bias)
        )
        return self  # chaining — model.fit(features, targets).predict(features)

    def predict(self, features: list[list[float]]) -> list[float]:
        """သင်ယူပြီးသား weights, bias ဖြင့် prediction သာ ပြန်တွက် (ထပ်မ update)။"""
        if self.weights is None or self.bias is None:
            raise RuntimeError("Call fit() before predict()")

        predictions: list[float] = []
        for feature_row in features:
            cleaned_feature_row = [float(value) for value in feature_row]
            predictions.append(
                self._predict_one(cleaned_feature_row, self.weights, self.bias)
            )
        return predictions

    def score(self, features: list[list[float]], targets: list[float]) -> float:
        """ပေးထားသော set ပေါ်တွင် R² တွက်သည် (fit ပြီးမှ)။"""
        if self.weights is None or self.bias is None:
            raise RuntimeError("Call fit() before score()")
        cleaned_features = [
            [float(value) for value in feature_row] for feature_row in features
        ]
        cleaned_targets = [float(value) for value in targets]
        return self._r_squared(
            cleaned_features, cleaned_targets, self.weights, self.bias
        )
