"""matplotlib ဖြင့် ပုံဆွဲ။ input များသည် plain Python list များ။"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # GUI မလို — ဖိုင်သို့ တိုက်ရိုက် သိမ်း
import matplotlib.pyplot as plt


def plot_fit(
    features: list[list[float]],
    targets: list[float],
    weights: list[float],
    bias: float,
    path: Path,
    title: str = "Linear regression fit",
    true_weights: list[float] | None = None,
    true_bias: float | None = None,
) -> None:
    """(x0, y) scatter + သင်ယူပြီး မျဉ်း (+ စစ်မှန် မျဉ်း optional)။

    1D feature အတွက်သာ — x0 ကို အလျားလိုက်၊ y ကို ဒေါင်လိုက်။
    """
    if not features or len(features[0]) < 1:
        raise ValueError("need at least one feature for plotting")

    feature_values = [feature_row[0] for feature_row in features]
    target_values = list(targets)

    feature_min = min(feature_values)
    feature_max = max(feature_values)
    # သင်ယူပြီး မျဉ်း၏ အစ/အဆုံး (1D → weight[0] သာ သုံး)
    fit_line_x = [feature_min, feature_max]
    fit_line_y = [weights[0] * feature_value + bias for feature_value in fit_line_x]

    figure, axes = plt.subplots(figsize=(7, 5))
    axes.scatter(
        feature_values,
        target_values,
        s=22,
        alpha=0.7,
        linewidths=0,
        label="data",
        c="#2563eb",
    )
    axes.plot(fit_line_x, fit_line_y, color="#dc2626", linewidth=2.0, label="fit")

    # စစ်မှန် မျဉ်း (အစိမ်း အစက်) — မော်ဒယ် ဘယ်လောက် နီးသလဲ မြင်ရန်
    if true_weights is not None and true_bias is not None:
        true_line_y = [
            true_weights[0] * feature_value + true_bias
            for feature_value in fit_line_x
        ]
        axes.plot(
            fit_line_x,
            true_line_y,
            color="#16a34a",
            linewidth=1.5,
            linestyle="--",
            label="true line",
        )

    axes.set_title(title)
    axes.set_xlabel("x0")
    axes.set_ylabel("y")
    axes.legend(loc="best")
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_loss(history: list[float], path: Path) -> None:
    """MSE vs epoch မျဉ်းကွေး — ဆင်းသင့်၊ ထို့နောက် ပြန့်သင့်။"""
    figure, axes = plt.subplots(figsize=(6, 4))
    epoch_numbers = list(range(1, len(history) + 1))
    axes.plot(epoch_numbers, history, marker="o", markersize=3, linewidth=1.5)
    axes.set_title("MSE over epochs")
    axes.set_xlabel("epoch")
    axes.set_ylabel("MSE")
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_residuals(
    features: list[list[float]],
    targets: list[float],
    predictions: list[float],
    path: Path,
) -> None:
    """Residuals (target − prediction) vs prediction — ကျပန်းပျံ့သင့်။"""
    residuals = [
        targets[sample_index] - predictions[sample_index]
        for sample_index in range(len(targets))
    ]

    figure, axes = plt.subplots(figsize=(6, 4))
    axes.scatter(
        predictions, residuals, s=22, alpha=0.7, linewidths=0, c="#7c3aed"
    )
    axes.axhline(0.0, color="black", linewidth=1.0, linestyle="--")  # အမှား = 0 မျဉ်း
    axes.set_title("Residuals vs predicted")
    axes.set_xlabel("predicted ŷ")
    axes.set_ylabel("residual y − ŷ")
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
