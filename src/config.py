"""Project-wide defaults (same role as JS `config.js`)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "output"

# --- Synthetic regression data ---
N_SAMPLES = 200
N_FEATURES = 1  # 1D → easy scatter + fit-line plots
TRUE_WEIGHTS = [2.5]  # y = 2.5 * x + bias + noise
TRUE_BIAS = -1.0
NOISE_STD = 1.5
X_LOW = -5.0
X_HIGH = 5.0
SEED = 42

# --- Gradient-descent hyperparameters ---
LEARNING_RATE = 0.05
N_EPOCHS = 200
TOL = 1e-6  # stop early when |Δloss| < tol
