"""Synthetic linear regression ဒေတာ ထုတ် / CSV သိမ်း / ဖတ်။

အမှတ်ပုံစံ —
  features = [x0]                 # ဥပမာ 1D (သို့မဟုတ် [x0, x1, ...])
  target   = y                    # ဂဏန်းတစ်လုံး

စစ်မှန် မျဉ်း —
  y = w · x + b + noise
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from config import (
    DATASET_DIR,
    N_FEATURES,
    N_SAMPLES,
    NOISE_STD,
    SEED,
    TRUE_BIAS,
    TRUE_WEIGHTS,
    X_HIGH,
    X_LOW,
)

REGRESSION_CSV = "regression.csv"  # features + y
PARAMS_CSV = "true_params.csv"  # စစ်မှန် w, b (နှိုင်းယှဉ်ရန်)


def generate_regression(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    true_weights: list[float] | None = None,
    true_bias: float = TRUE_BIAS,
    noise_std: float = NOISE_STD,
    x_low: float = X_LOW,
    x_high: float = X_HIGH,
    seed: int = SEED,
) -> tuple[list[list[float]], list[float], list[float], float]:
    """X ~ Uniform, y = w·x + b + Normal(0, noise_std) ထုတ်သည်။

    ပြန်ပေး —
      features     — feature vector များ (အရှည် = n_samples)
      targets      — y တန်ဖိုးများ
      true_weights — ဒေတာထုတ်သည့် စစ်မှန် weights
      true_bias    — ဒေတာထုတ်သည့် စစ်မှန် bias
    """
    rng = random.Random(seed)
    weights = list(true_weights) if true_weights is not None else list(TRUE_WEIGHTS)

    # weight အရေအတွက်ကို n_features နှင့် တူအောင် ဖြည့် / ဖြတ်
    if len(weights) != n_features:
        if len(weights) < n_features:
            weights = weights + [1.0] * (n_features - len(weights))
        else:
            weights = weights[:n_features]

    features: list[list[float]] = []
    targets: list[float] = []

    for _ in range(n_samples):
        # feature တိုင်းကို [x_low, x_high] အတွင်း ကျပန်းရွေး
        point: list[float] = []
        for _f in range(n_features):
            point.append(rng.uniform(x_low, x_high))

        # y = b + Σ (w_i * x_i) + noise
        y = true_bias
        for i in range(n_features):
            y += weights[i] * point[i]
        y += rng.gauss(0.0, noise_std)  # Normal noise ထည့်

        features.append(point)
        targets.append(y)

    return features, targets, weights, true_bias


def _feature_header(n_features: int) -> list[str]:
    """CSV header — x0,x1,... + y။"""
    cols = [f"x{i}" for i in range(n_features)]
    cols.append("y")
    return cols


def save_dataset(
    features: list[list[float]],
    targets: list[float],
    true_weights: list[float],
    true_bias: float,
    path: Path | None = None,
) -> Path:
    """features+y → regression.csv၊ စစ်မှန် w/b → true_params.csv။"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / REGRESSION_CSV)
    params_path = path.with_name(PARAMS_CSV)

    n_features = len(features[0])

    # အဓိက ဒေတာ ဖိုင်
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_feature_header(n_features))
        for i in range(len(features)):
            row = [f"{value:.6f}" for value in features[i]]
            row.append(f"{targets[i]:.6f}")
            writer.writerow(row)

    # စစ်မှန် parameters (မော်ဒယ်က ရှာရမည့် ပစ်မှတ်)
    with params_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        header = [f"weight_{i}" for i in range(len(true_weights))] + ["bias"]
        writer.writerow(header)
        row = [f"{w:.6f}" for w in true_weights] + [f"{true_bias:.6f}"]
        writer.writerow(row)

    return path


def load_dataset(
    path: Path | None = None,
) -> tuple[list[list[float]], list[float], list[float], float]:
    """CSV နှစ်ဖိုင်မှ (features, targets, true_weights, true_bias) ပြန်ဖတ်သည်။"""
    path = path or (DATASET_DIR / REGRESSION_CSV)
    params_path = path.with_name(PARAMS_CSV)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `make data` first.")
    if not params_path.exists():
        raise FileNotFoundError(f"Params not found: {params_path}. Run `make data` first.")

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    if len(rows) < 2:
        raise ValueError(f"Dataset is empty: {path}")

    features: list[list[float]] = []
    targets: list[float] = []
    for row in rows[1:]:  # header ကျော်
        features.append([float(v) for v in row[:-1]])  # နောက်ဆုံးကော်လံ မဟုတ်သမျှ = x
        targets.append(float(row[-1]))  # နောက်ဆုံးကော်လံ = y

    with params_path.open(encoding="utf-8", newline="") as file:
        param_rows = list(csv.reader(file))
    if len(param_rows) < 2:
        raise ValueError(f"Params file is empty: {params_path}")

    values = [float(v) for v in param_rows[1]]
    true_weights = values[:-1]  # ရှေ့ = weights
    true_bias = values[-1]  # နောက်ဆုံး = bias

    return features, targets, true_weights, true_bias


def ensure_dataset(
    force: bool = False,
    **kwargs,
) -> tuple[list[list[float]], list[float], list[float], float]:
    """CSV ရှိပြီး force=False → ဖတ်; မဟုတ်ရင် ထုတ်ပြီး သိမ်း။

    လုပ်ပုံ —
      ဖိုင်ရှိပြီး force မဟုတ် → load_dataset()
      မဟုတ်ရင် generate_regression() → save_dataset() → ပြန်ပေး
    """
    path = DATASET_DIR / REGRESSION_CSV
    params_path = DATASET_DIR / PARAMS_CSV

    if path.exists() and params_path.exists() and not force:
        return load_dataset(path)

    features, targets, weights, bias = generate_regression(**kwargs)
    save_dataset(features, targets, weights, bias, path)
    return features, targets, weights, bias
