"""Draw charts with matplotlib. Inputs are plain Python lists."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
    """Scatter of (x0, y) plus predicted line (1D features only)."""
    if not features or len(features[0]) < 1:
        raise ValueError("need at least one feature for plotting")

    xs = [row[0] for row in features]
    ys = list(targets)

    x_min = min(xs)
    x_max = max(xs)
    # line endpoints from learned model (uses only first weight for 1D plot)
    line_x = [x_min, x_max]
    line_y = [weights[0] * x + bias for x in line_x]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, s=22, alpha=0.7, linewidths=0, label="data", c="#2563eb")
    ax.plot(line_x, line_y, color="#dc2626", linewidth=2.0, label="fit")

    if true_weights is not None and true_bias is not None:
        true_y = [true_weights[0] * x + true_bias for x in line_x]
        ax.plot(
            line_x,
            true_y,
            color="#16a34a",
            linewidth=1.5,
            linestyle="--",
            label="true line",
        )

    ax.set_title(title)
    ax.set_xlabel("x0")
    ax.set_ylabel("y")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loss(history: list[float], path: Path) -> None:
    """Line chart of MSE vs epoch."""
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = list(range(1, len(history) + 1))
    ax.plot(epochs, history, marker="o", markersize=3, linewidth=1.5)
    ax.set_title("MSE over epochs")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(
    features: list[list[float]],
    targets: list[float],
    predictions: list[float],
    path: Path,
) -> None:
    """Residuals (y − ŷ) vs predicted values."""
    residuals = [targets[i] - predictions[i] for i in range(len(targets))]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(predictions, residuals, s=22, alpha=0.7, linewidths=0, c="#7c3aed")
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title("Residuals vs predicted")
    ax.set_xlabel("predicted ŷ")
    ax.set_ylabel("residual y − ŷ")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
