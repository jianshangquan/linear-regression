"""Synthetic linear regression data — generate / CSV save / load.

Row shape:
  features = [x0]  (or [x0, x1, ...] if n_features > 1)
  target   = y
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

REGRESSION_CSV = "regression.csv"
PARAMS_CSV = "true_params.csv"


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
    """Draw X ~ Uniform, y = w·x + b + Normal(0, noise_std).

    Returns:
      features     — list of feature vectors
      targets      — list of y values
      true_weights — generating weights
      true_bias    — generating bias
    """
    rng = random.Random(seed)
    weights = list(true_weights) if true_weights is not None else list(TRUE_WEIGHTS)

    if len(weights) != n_features:
        # pad / trim so length matches n_features
        if len(weights) < n_features:
            weights = weights + [1.0] * (n_features - len(weights))
        else:
            weights = weights[:n_features]

    features: list[list[float]] = []
    targets: list[float] = []

    for _ in range(n_samples):
        point: list[float] = []
        for _f in range(n_features):
            point.append(rng.uniform(x_low, x_high))

        y = true_bias
        for i in range(n_features):
            y += weights[i] * point[i]
        y += rng.gauss(0.0, noise_std)

        features.append(point)
        targets.append(y)

    return features, targets, weights, true_bias


def _feature_header(n_features: int) -> list[str]:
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
    """Write regression.csv (x0..y) and true_params.csv (weight_*, bias)."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / REGRESSION_CSV)
    params_path = path.with_name(PARAMS_CSV)

    n_features = len(features[0])

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_feature_header(n_features))
        for i in range(len(features)):
            row = [f"{value:.6f}" for value in features[i]]
            row.append(f"{targets[i]:.6f}")
            writer.writerow(row)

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
    """Load (features, targets, true_weights, true_bias) from CSV pair."""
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
    for row in rows[1:]:
        features.append([float(v) for v in row[:-1]])
        targets.append(float(row[-1]))

    with params_path.open(encoding="utf-8", newline="") as file:
        param_rows = list(csv.reader(file))
    if len(param_rows) < 2:
        raise ValueError(f"Params file is empty: {params_path}")

    values = [float(v) for v in param_rows[1]]
    true_weights = values[:-1]
    true_bias = values[-1]

    return features, targets, true_weights, true_bias


def ensure_dataset(
    force: bool = False,
    **kwargs,
) -> tuple[list[list[float]], list[float], list[float], float]:
    """Load existing CSV, or generate + save when missing / force=True."""
    path = DATASET_DIR / REGRESSION_CSV
    params_path = DATASET_DIR / PARAMS_CSV

    if path.exists() and params_path.exists() and not force:
        return load_dataset(path)

    features, targets, weights, bias = generate_regression(**kwargs)
    save_dataset(features, targets, weights, bias, path)
    return features, targets, weights, bias
