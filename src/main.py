"""CLI entry point — command-line မှ ခေါ်သည့် အဓိက ဖိုင်။

subcommand များ —
  data  → synthetic regression ဒေတာ ထုတ် / သိမ်း
  run   → linear regression fit လုပ်ပြီး ပုံ + metrics ရေး
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import LEARNING_RATE, N_EPOCHS, OUTPUT_DIR, SEED, TOLERANCE
from dataset import ensure_dataset
from linear_regression import LinearRegression
from visualize import plot_fit, plot_loss, plot_residuals


def cmd_data(arguments: argparse.Namespace) -> None:
    """`data` command — regression dataset ထုတ်ပြီး CSV သိမ်းသည်။"""
    features, targets, true_weights, true_bias = ensure_dataset(
        force=arguments.force, seed=arguments.seed
    )
    dataset_path = Path(__file__).resolve().parents[1] / "dataset" / "regression.csv"

    print(f"Saved {len(features)} samples → {dataset_path}")
    print(f"  features={len(features[0])}  noise around true line")
    print(f"  true weights: {true_weights}")
    print(f"  true bias:    {true_bias}")


def cmd_run(arguments: argparse.Namespace) -> None:
    """`run` command — fit လုပ်ပြီး output/ သို့ ရလဒ်ရေးသည်။"""
    features, targets, true_weights, true_bias = ensure_dataset(
        force=False, seed=arguments.seed
    )

    model = LinearRegression(
        learning_rate=arguments.learning_rate,
        n_epochs=arguments.epochs,
        tolerance=arguments.tolerance,
        seed=arguments.seed,
    )
    model.fit(features, targets)
    predictions = model.predict(features)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fit_path = OUTPUT_DIR / "fit.png"
    loss_path = OUTPUT_DIR / "loss.png"
    residuals_path = OUTPUT_DIR / "residuals.png"
    result_path = OUTPUT_DIR / "result.json"
    metrics_path = OUTPUT_DIR / "metrics.json"

    # scatter + fit မျဉ်း (+ စစ်မှန် မျဉ်း)
    plot_fit(
        features,
        targets,
        model.weights or [],
        model.bias if model.bias is not None else 0.0,
        fit_path,
        title=(
            f"Linear regression "
            f"(epochs={model.n_epochs_}, learning_rate={arguments.learning_rate})"
        ),
        true_weights=true_weights,
        true_bias=true_bias,
    )
    # MSE vs epoch
    plot_loss(model.history_, loss_path)
    # residual scatter
    plot_residuals(features, targets, predictions, residuals_path)

    # ရလဒ်အပြည့်အစုံကို JSON အဖြစ် သိမ်း
    result = {
        "weights": model.weights,
        "bias": model.bias,
        "true_weights": true_weights,
        "true_bias": true_bias,
        "predictions": predictions,
        "targets": targets,
        "mse": model.mse_,
        "r2": model.r2_,
        "history": model.history_,
        "n_epochs": model.n_epochs_,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    # အကျဉ်းချုပ် ကိန်းဂဏန်းများ
    metrics = {
        "n_samples": len(features),
        "n_features": len(features[0]),
        "n_epochs": model.n_epochs_,
        "learning_rate": arguments.learning_rate,
        "tolerance": arguments.tolerance,
        "mse": model.mse_,
        "r2": model.r2_,
        "weights": model.weights,
        "bias": model.bias,
        "true_weights": true_weights,
        "true_bias": true_bias,
        "seed": arguments.seed,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Finished in {model.n_epochs_} epochs")
    print(f"MSE: {model.mse_:.6f}")
    print(f"R²:  {model.r2_:.6f}")
    print(f"weights: {model.weights}")
    print(f"bias:    {model.bias}")
    print(f"true:    weights={true_weights}  bias={true_bias}")
    print(f"Wrote {fit_path}")
    print(f"Wrote {loss_path}")
    print(f"Wrote {residuals_path}")
    print(f"Wrote {result_path}")
    print(f"Wrote {metrics_path}")


def build_cmd_parser() -> argparse.ArgumentParser:
    """argparse subcommands တည်ဆောက်သည်။

    set_defaults(func=...) ဖြင့် subcommand တိုင်းကို handler ချိတ်သည်။
    ဥပမာ — `data` ရွေးလျှင် arguments.func = cmd_data
    """
    parser = argparse.ArgumentParser(
        description="Pure-Python linear regression experiment"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser(
        "data", help="Generate synthetic regression dataset"
    )
    data_parser.add_argument(
        "--force", action="store_true", help="Regenerate even if CSV exists"
    )
    data_parser.add_argument("--seed", type=int, default=SEED)
    data_parser.set_defaults(func=cmd_data)

    run_parser = subparsers.add_parser("run", help="Fit model and write plots/metrics")
    run_parser.add_argument(
        "--learning-rate", type=float, default=LEARNING_RATE, dest="learning_rate"
    )
    run_parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    run_parser.add_argument(
        "--tolerance", type=float, default=TOLERANCE, dest="tolerance"
    )
    run_parser.add_argument("--seed", type=int, default=SEED)
    run_parser.set_defaults(func=cmd_run)

    return parser


def main() -> None:
    # ၁) parser တည်ဆောက်  ၂) argv ဖတ်  ၃) ရွေးထားသော handler ကို ခေါ်
    parser = build_cmd_parser()
    arguments = parser.parse_args()
    arguments.func(arguments)


if __name__ == "__main__":
    main()
