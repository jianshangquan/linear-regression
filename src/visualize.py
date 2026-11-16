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

    xs = [row[0] for row in features]
    ys = list(targets)

    x_min = min(xs)
    x_max = max(xs)
    # သင်ယူပြီး မျဉ်း၏ အစ/အဆုံး (1D → weight[0] သာ သုံး)
    line_x = [x_min, x_max]
    line_y = [weights[0] * x + bias for x in line_x]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, s=22, alpha=0.7, linewidths=0, label="data", c="#2563eb")
    ax.plot(line_x, line_y, color="#dc2626", linewidth=2.0, label="fit")

    # စစ်မှန် မျဉ်း (အစိမ်း အစက်) — မော်ဒယ် ဘယ်လောက် နီးသလဲ မြင်ရန်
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
    """MSE vs epoch မျဉ်းကွေး — ဆင်းသင့်၊ ထို့နောက် ပြန့်သင့်။"""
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
    """Residuals (y − ŷ) vs ŷ — ကျပန်းပျံ့သင့်၊ ပုံစံရှိရင် မော်ဒယ် မလုံလောက်။"""
    residuals = [targets[i] - predictions[i] for i in range(len(targets))]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(predictions, residuals, s=22, alpha=0.7, linewidths=0, c="#7c3aed")
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")  # အမှား = 0 မျဉ်း
    ax.set_title("Residuals vs predicted")
    ax.set_xlabel("predicted ŷ")
    ax.set_ylabel("residual y − ŷ")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
