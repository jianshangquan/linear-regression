"""Pure Python list များဖြင့် Linear Regression (NumPy / PyTorch မသုံး)။

မော်ဒယ် —
  ŷ = w · x + b

Loss (MSE) —
  L = (1/n) Σ (ŷ_i − y_i)²

epoch တိုင်း အပ်ဒိတ် —
  w ← w − lr * ∂L/∂w
  b ← b − lr * ∂L/∂b

Batch gradient descent —
  ဒေတာအားလုံးကို တစ်ခါတည်း သုံးပြီး gradient တွက် (SGD မဟုတ်)။
"""

from __future__ import annotations


class LinearRegression:
    """ŷ = w·x + b ကို MSE gradient descent ဖြင့် သင်ယူသည်။"""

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

        self.learning_rate = learning_rate  # ခြေလှမ်းအရွယ် (lr)
        self.n_epochs = n_epochs  # epoch အများဆုံး
        self.tolerance = tolerance  # loss မပြောင်းသလောက်ရင် ရပ်
        self.seed = seed  # အနာဂတ် random init အတွက် သိမ်း

        # fit() ပြီးမှ ပြည့်မည်
        self.weights: list[float] | None = None  # သင်ယူပြီး w
        self.bias: float | None = None  # သင်ယူပြီး b
        self.history_: list[float] = []  # epoch တိုင်း၏ MSE
        self.n_epochs_: int = 0  # အမှန်တကယ် လုပ်ခဲ့သော epoch
        self.mse_: float | None = None  # နောက်ဆုံး MSE
        self.r2_: float | None = None  # နောက်ဆုံး R² (1 = ပြီးပြည့်)

    def _dot(self, a: list[float], b: list[float]) -> float:
        """Dot product — a₀b₀ + a₁b₁ + … (JS: a.reduce((s,x,i)=>s+x*b[i],0))။"""
        total = 0.0
        for i in range(len(a)):
            total += a[i] * b[i]
        return total

    def _predict_one(self, features: list[float], weights: list[float], bias: float) -> float:
        """အမှတ်တစ်ခုအတွက် ŷ = w·x + b။"""
        return self._dot(weights, features) + bias

    def _mse(
        self,
        features: list[list[float]],
        targets: list[float],
        weights: list[float],
        bias: float,
    ) -> float:
        """Mean Squared Error — အမှား² ၏ ပျမ်းမျှ။"""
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
        """R² = 1 − SS_res/SS_tot — မော်ဒယ်က mean ထက် ဘယ်လောက် ပိုကောင်းသလဲ။

        1.0 နီး → မျဉ်းက ဒေတာကို ကောင်းကောင်း ဖော်ပြ
        0.0 နီး → mean y ခန့်မှန်းသလောက်သာ
        """
        n = len(targets)
        mean_y = sum(targets) / n
        ss_tot = 0.0  # စုစုပေါင်း ကွဲပြားမှု (mean မှ)
        ss_res = 0.0  # ကျန်အမှား (prediction မှ)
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
        """MSE အတွက် ∂L/∂w နှင့် ∂L/∂b (batch ပျမ်းမျှ)။

        ∂L/∂w_j = (2/n) Σ (ŷ − y) * x_j
        ∂L/∂b   = (2/n) Σ (ŷ − y)
        """
        n = len(targets)
        n_features = len(weights)
        grad_w = [0.0] * n_features
        grad_b = 0.0

        for i in range(n):
            # ŷ − y = အမှား (အပေါင်း = ခန့်မှန်းပိုများ)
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
        """features/targets ပေါ်တွင် gradient descent ထပ်လုပ်ပြီး w, b သိမ်းသည်။"""
        if not features or not targets:
            raise ValueError("features and targets must be non-empty")
        if len(features) != len(targets):
            raise ValueError("features and targets must have the same length")

        n_features = len(features[0])
        for row in features:
            if len(row) != n_features:
                raise ValueError("all feature rows must have the same length")

        # float list အဖြစ် ကော်ပီယူ
        clean_x: list[list[float]] = [[float(v) for v in row] for row in features]
        clean_y: list[float] = [float(v) for v in targets]

        # သုညမှ စတင် (deterministic)
        weights = [0.0] * n_features
        bias = 0.0
        self.history_ = []
        prev_loss = None

        for epoch in range(1, self.n_epochs + 1):
            # ၁) gradient တွက်
            grad_w, grad_b = self._gradients(clean_x, clean_y, weights, bias)
            # ၂) ဆင်းသက်သော ဦးတည်သို့ ရွှေ့ (minus lr * grad)
            for j in range(n_features):
                weights[j] -= self.learning_rate * grad_w[j]
            bias -= self.learning_rate * grad_b

            # ၃) loss မှတ်၊ early stop စစ်
            loss = self._mse(clean_x, clean_y, weights, bias)
            self.history_.append(loss)
            self.n_epochs_ = epoch

            if prev_loss is not None and abs(prev_loss - loss) < self.tolerance:
                break  # loss မပြောင်းတော့ → ရပ်
            prev_loss = loss

        self.weights = weights
        self.bias = bias
        self.mse_ = float(loss)
        self.r2_ = float(self._r2(clean_x, clean_y, weights, bias))
        return self  # chaining — model.fit(X, y).predict(X)

    def predict(self, features: list[list[float]]) -> list[float]:
        """သင်ယူပြီးသား w, b ဖြင့် ŷ သာ ပြန်တွက် (ထပ်မ update)။"""
        if self.weights is None or self.bias is None:
            raise RuntimeError("Call fit() before predict()")

        preds: list[float] = []
        for row in features:
            clean = [float(v) for v in row]
            preds.append(self._predict_one(clean, self.weights, self.bias))
        return preds

    def score(self, features: list[list[float]], targets: list[float]) -> float:
        """ပေးထားသော set ပေါ်တွင် R² တွက်သည် (fit ပြီးမှ)။"""
        if self.weights is None or self.bias is None:
            raise RuntimeError("Call fit() before score()")
        clean_x = [[float(v) for v in row] for row in features]
        clean_y = [float(v) for v in targets]
        return self._r2(clean_x, clean_y, self.weights, self.bias)
