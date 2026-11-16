# Linear regression (pure Python)

Batch gradient descent on plain lists: predict → MSE → update weights/bias until loss stops moving.

```text
X (n_samples, n_features), y
  → ŷ = w · x + b
  → L = mean((ŷ − y)²)
  → w ← w − lr · ∂L/∂w
  → b ← b − lr · ∂L/∂b
```

No NumPy / PyTorch in `src/` — only the Python standard library (plus matplotlib for plots).

## Tutorial

Video walkthroughs:

- [Linear regression — part 1 (YouTube)](https://www.youtube.com/watch?v=3dhcmeOTZ_Q)
- [Linear regression — part 2 (YouTube)](https://www.youtube.com/watch?v=gPfgB4ew3RY)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Generate data

```bash
make data
# or: python3 src/main.py data --force
```

Writes `dataset/regression.csv` + `dataset/true_params.csv` (synthetic 1D line + noise).

## Run regression

```bash
make run
make run LEARNING_RATE=0.01 EPOCHS=500 SEED=0
# or: python3 src/main.py run --learning-rate 0.05 --epochs 200
```

Writes:

- `output/fit.png` — scatter + learned line (+ true line)
- `output/loss.png` — MSE vs epoch
- `output/residuals.png` — residuals vs predicted
- `output/result.json` — weights, predictions, history
- `output/metrics.json` — summary stats

## Notebook

```bash
jupyter notebook jupyter-notebook/linear_regression.ipynb
```

Interactive walkthrough of data → fit → plots → learning-rate sweep → one manual epoch.

## Clean

```bash
make clean
```

## Layout

| Path | Description |
|------|-------------|
| `src/linear_regression.py` | `LinearRegression` fit / predict on Python lists |
| `src/dataset.py` | line + noise generation + CSV load/save |
| `src/visualize.py` | fit / loss / residual plots |
| `src/main.py` | `data` / `run` CLI |
| `src/config.py` | default paths and hyperparameters |
| `jupyter-notebook/linear_regression.ipynb` | interactive demo |
| `dataset/` | `regression.csv`, `true_params.csv` |
| `output/` | plots and metrics |
