"""Synthetic linear regression ဒေတာ ထုတ် / CSV သိမ်း / ဖတ်။

အမှတ်ပုံစံ —
  features = [x0]                 # ဥပမာ 1D (သို့မဟုတ် [x0, x1, ...])
  target   = y                    # ဂဏန်းတစ်လုံး

စစ်မှန် မျဉ်း —
  y = weight · x + bias + noise
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from config import (
    DATASET_DIR,
    FEATURE_HIGH,
    FEATURE_LOW,
    N_FEATURES,
    N_SAMPLES,
    NOISE_STD,
    SEED,
    TRUE_BIAS,
    TRUE_WEIGHTS,
)

REGRESSION_CSV = "regression.csv"  # features + target
PARAMS_CSV = "true_params.csv"  # စစ်မှန် weights, bias (နှိုင်းယှဉ်ရန်)


def generate_regression(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    true_weights: list[float] | None = None,
    true_bias: float = TRUE_BIAS,
    noise_std: float = NOISE_STD,
    feature_low: float = FEATURE_LOW,
    feature_high: float = FEATURE_HIGH,
    seed: int = SEED,
) -> tuple[list[list[float]], list[float], list[float], float]:
    """feature ~ Uniform, target = weight·x + bias + Normal(0, noise_std) ထုတ်သည်။

    ပြန်ပေး —
      features     — feature vector များ (အရှည် = n_samples)
      targets      — target တန်ဖိုးများ
      true_weights — ဒေတာထုတ်သည့် စစ်မှန် weights
      true_bias    — ဒေတာထုတ်သည့် စစ်မှန် bias
    """
    random_generator = random.Random(seed)
    weights = list(true_weights) if true_weights is not None else list(TRUE_WEIGHTS)

    # weight အရေအတွက်ကို n_features နှင့် တူအောင် ဖြည့် / ဖြတ်
    if len(weights) != n_features:
        if len(weights) < n_features:
            weights = weights + [1.0] * (n_features - len(weights))
        else:
            weights = weights[:n_features]

    features: list[list[float]] = []
    targets: list[float] = []

    for _sample_index in range(n_samples):
        # feature တိုင်းကို [feature_low, feature_high] အတွင်း ကျပန်းရွေး
        feature_vector: list[float] = []
        for _feature_index in range(n_features):
            feature_vector.append(random_generator.uniform(feature_low, feature_high))

        # target = bias + Σ (weight_i * feature_i) + noise
        target_value = true_bias
        for feature_index in range(n_features):
            target_value += weights[feature_index] * feature_vector[feature_index]
        target_value += random_generator.gauss(0.0, noise_std)  # Normal noise ထည့်

        features.append(feature_vector)
        targets.append(target_value)

    return features, targets, weights, true_bias


def _feature_header(n_features: int) -> list[str]:
    """CSV header — x0,x1,... + y။"""
    column_names = [f"x{feature_index}" for feature_index in range(n_features)]
    column_names.append("y")
    return column_names


def save_dataset(
    features: list[list[float]],
    targets: list[float],
    true_weights: list[float],
    true_bias: float,
    path: Path | None = None,
) -> Path:
    """features+target → regression.csv၊ စစ်မှန် weights/bias → true_params.csv။"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / REGRESSION_CSV)
    params_path = path.with_name(PARAMS_CSV)

    n_features = len(features[0])

    # အဓိက ဒေတာ ဖိုင်
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_feature_header(n_features))
        for sample_index in range(len(features)):
            data_row = [f"{value:.6f}" for value in features[sample_index]]
            data_row.append(f"{targets[sample_index]:.6f}")
            writer.writerow(data_row)

    # စစ်မှန် parameters (မော်ဒယ်က ရှာရမည့် ပစ်မှတ်)
    with params_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        header = [f"weight_{weight_index}" for weight_index in range(len(true_weights))]
        header.append("bias")
        writer.writerow(header)
        params_row = [f"{weight:.6f}" for weight in true_weights]
        params_row.append(f"{true_bias:.6f}")
        writer.writerow(params_row)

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
    for data_row in rows[1:]:  # header ကျော်
        # နောက်ဆုံးကော်လံ မဟုတ်သမျှ = features
        features.append([float(cell_value) for cell_value in data_row[:-1]])
        targets.append(float(data_row[-1]))  # နောက်ဆုံးကော်လံ = target

    with params_path.open(encoding="utf-8", newline="") as file:
        param_rows = list(csv.reader(file))
    if len(param_rows) < 2:
        raise ValueError(f"Params file is empty: {params_path}")

    param_values = [float(cell_value) for cell_value in param_rows[1]]
    true_weights = param_values[:-1]  # ရှေ့ = weights
    true_bias = param_values[-1]  # နောက်ဆုံး = bias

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

    features, targets, true_weights, true_bias = generate_regression(**kwargs)
    save_dataset(features, targets, true_weights, true_bias, path)
    return features, targets, true_weights, true_bias
