"""Standalone training script for the Outfit Suggestion ML models (Random Forest + Linear Regression)."""

from pathlib import Path
from app.ml_core import train_and_save_models


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    print("Generating dataset and training Random Forest & Linear Regression models...")
    metadata = train_and_save_models(base_dir)
    rf = metadata["random_forest"]
    lr = metadata["linear_regression"]
    print(f"Dataset samples       : {metadata['n_samples']}")
    print(f"Random Forest Accuracy: {rf['accuracy']:.4f}")
    print(f"Linear Regression R2  : {lr['r2_score']:.4f} | MAE: {lr['mae']:.4f} | RMSE: {lr['rmse']:.4f}")
    print(f"Saved artifacts to    : {base_dir / 'models'}")


if __name__ == "__main__":
    main()
