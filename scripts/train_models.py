"""
Phase 6: Machine Learning Model Training
=========================================

Executes Phase 6 of the StockSense pipeline:
    1. Loads the prepared training and testing datasets from Phase 5.
    2. Loads close prices from the engineered dataset (for baseline model).
    3. Reads model hyperparameters from config/config.yaml.
    4. Trains all models: Baseline, Linear Regression, Random Forest, XGBoost.
    5. Saves trained models to models/trained/.
    6. Saves training metadata to models/metadata/.
    7. Validates that models can be loaded and generate predictions.

Usage:
    python scripts/train_models.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to Python path so we can import from src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_training import (
    train_all_models,
    save_model,
    load_model,
)
from src.utils import (
    setup_logging,
    PROCESSED_DATA_DIR,
    TRAINED_MODELS_DIR,
    MODEL_METADATA_DIR,
    CONFIG_DIR,
    load_config,
)

logger = setup_logging(__name__)


def load_phase5_data() -> tuple:
    """
    Load the prepared training and testing datasets from Phase 5.

    Returns:
        Tuple of (X_train, y_train, X_test, y_test).
    """
    X_train = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv", index_col="Date", parse_dates=True)
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv", index_col="Date", parse_dates=True)
    y_train = pd.read_csv(PROCESSED_DATA_DIR / "y_train.csv", index_col="Date", parse_dates=True).squeeze()
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv", index_col="Date", parse_dates=True).squeeze()

    logger.info(f"Loaded X_train: {X_train.shape}, y_train: {y_train.shape}")
    logger.info(f"Loaded X_test: {X_test.shape}, y_test: {y_test.shape}")
    return X_train, y_train, X_test, y_test


def load_close_prices() -> tuple:
    """
    Load actual Close prices from the engineered dataset for baseline model.

    Returns:
        Tuple of (close_prices_train, close_prices_test) aligned with X_train/X_test indices.
    """
    engineered = pd.read_csv(
        PROCESSED_DATA_DIR / "engineered_reliance.csv",
        index_col="Date",
        parse_dates=True,
    )
    close_prices = engineered["Close"]

    # Load train/test indices to align
    X_train_idx = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv", index_col="Date", parse_dates=True, nrows=0)
    X_test_idx = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv", index_col="Date", parse_dates=True, nrows=0)

    close_prices_train = close_prices.reindex(X_train_idx.index)
    close_prices_test = close_prices.reindex(X_test_idx.index)

    logger.info(f"Loaded close prices: train={len(close_prices_train)}, test={len(close_prices_test)}")
    return close_prices_train, close_prices_test


def validate_data(X_train, y_train, X_test, y_test) -> None:
    """
    Validate the training and testing datasets before model training.

    Checks:
        - Shapes of all datasets.
        - Matching feature and target indices.
        - No missing or infinite values.
        - Correct chronological order.
        - Identical feature columns in training and testing datasets.

    Raises:
        ValueError: If any validation check fails.
    """
    logger.info("Validating training and testing datasets...")

    # Shapes
    assert len(X_train) == len(y_train), "X_train and y_train row count mismatch"
    assert len(X_test) == len(y_test), "X_test and y_test row count mismatch"
    logger.info(f"Shapes: X_train={X_train.shape}, y_train={y_train.shape}, "
                f"X_test={X_test.shape}, y_test={y_test.shape}")

    # Index alignment
    assert X_train.index.equals(y_train.index), "X_train and y_train indices do not match"
    assert X_test.index.equals(y_test.index), "X_test and y_test indices do not match"
    logger.info("Index alignment: OK")

    # No NaN or Inf
    assert not X_train.isna().any().any(), "X_train contains NaN values"
    assert not y_train.isna().any(), "y_train contains NaN values"
    assert not X_test.isna().any().any(), "X_test contains NaN values"
    assert not y_test.isna().any(), "y_test contains NaN values"

    numeric_train = X_train.select_dtypes(include=[np.number])
    numeric_test = X_test.select_dtypes(include=[np.number])
    assert not np.isinf(numeric_train).any().any(), "X_train contains infinite values"
    assert not np.isinf(numeric_test).any().any(), "X_test contains infinite values"
    assert not np.isinf(y_train).any(), "y_train contains infinite values"
    assert not np.isinf(y_test).any(), "y_test contains infinite values"
    logger.info("NaN/Inf check: OK")

    # Chronological order
    assert X_train.index.is_monotonic_increasing, "X_train is not chronologically sorted"
    assert X_test.index.is_monotonic_increasing, "X_test is not chronologically sorted"
    assert X_train.index.max() <= X_test.index.min(), "Train/Test date overlap (leakage)"
    logger.info(f"Chronological order: train [{X_train.index.min()} to {X_train.index.max()}], "
                f"test [{X_test.index.min()} to {X_test.index.max()}]")

    # Identical feature columns
    assert list(X_train.columns) == list(X_test.columns), "Feature columns differ between train and test"
    logger.info(f"Feature columns match: {len(X_train.columns)} features")

    logger.info("All validation checks passed.")


def validate_models(results: dict, X_test: pd.DataFrame) -> None:
    """
    Validate that all trained models can be loaded and generate predictions.

    Args:
        results: Dictionary from train_all_models().
        X_test: Test feature matrix for prediction shape check.
    """
    logger.info("Validating trained models...")

    for name, result in results.items():
        metrics = result["metrics"]
        model_obj = result["model"]

        # Check metrics exist
        assert "test_rmse" in metrics, f"{name}: missing test_rmse in metrics"
        assert "test_r2" in metrics, f"{name}: missing test_r2 in metrics"
        logger.info(f"  {name}: metrics present (RMSE={metrics['test_rmse']:.4f}, "
                    f"R²={metrics['test_r2']:.4f})")

        # For non-baseline models, check that the model object can predict
        if name != "baseline":
            try:
                predictions = model_obj.predict(X_test)
                assert len(predictions) == len(X_test), \
                    f"{name}: prediction count mismatch ({len(predictions)} vs {len(X_test)})"
                assert not np.isinf(predictions).any(), f"{name}: predictions contain Inf"
                logger.info(f"  {name}: prediction OK ({len(predictions)} predictions)")
            except Exception as exc:
                logger.error(f"  {name}: prediction failed - {exc}")
                raise

    logger.info("All model validation checks passed.")


def main() -> None:
    """Main execution function for Phase 6: Model Training."""
    logger.info("=" * 60)
    logger.info("StockSense - Phase 6: Machine Learning Model Training")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Load configuration
    # ------------------------------------------------------------------
    config_path = CONFIG_DIR / "config.yaml"
    config = load_config(config_path)
    logger.info(f"Configuration loaded from {config_path}")

    # ------------------------------------------------------------------
    # Step 1: Load Phase 5 datasets
    # ------------------------------------------------------------------
    logger.info("\n[Step 1/4] Loading prepared datasets...")
    X_train, y_train, X_test, y_test = load_phase5_data()

    # ------------------------------------------------------------------
    # Step 2: Validate data
    # ------------------------------------------------------------------
    logger.info("\n[Step 2/4] Validating datasets...")
    validate_data(X_train, y_train, X_test, y_test)

    # ------------------------------------------------------------------
    # Step 3: Load close prices for baseline
    # ------------------------------------------------------------------
    logger.info("\n[Step 3/4] Loading close prices for baseline model...")
    close_prices_train, close_prices_test = load_close_prices()

    # ------------------------------------------------------------------
    # Step 4: Train all models
    # ------------------------------------------------------------------
    logger.info("\n[Step 4/4] Training all models...")
    results = train_all_models(
        X_train, y_train, X_test, y_test,
        close_prices_train=close_prices_train,
        close_prices_test=close_prices_test,
        config=config,
    )

    # ------------------------------------------------------------------
    # Step 5: Validate models
    # ------------------------------------------------------------------
    logger.info("\n[Step 5/5] Validating trained models...")
    validate_models(results, X_test)

    # ------------------------------------------------------------------
    # Step 6: Save models and metadata
    # ------------------------------------------------------------------
    logger.info("\n[Step 6/6] Saving models and metadata...")

    model_config = config.get("model", {})
    default_model_name = model_config.get("model_name", "model.pkl")
    default_metadata_name = model_config.get("metadata_name", "metadata.json")

    # Save baseline (model_info dict, not an estimator)
    baseline_info = results["baseline"]["model"]
    baseline_metrics = results["baseline"]["metrics"]
    save_model(
        baseline_info,
        baseline_metrics,
        model_name="baseline_model.pkl",
        metadata_name="baseline_metadata.json",
    )

    # Save Linear Regression
    lr_model = results["linear_regression"]["model"]
    lr_metrics = results["linear_regression"]["metrics"]
    save_model(
        lr_model,
        lr_metrics,
        model_name="linear_regression.pkl",
        metadata_name="linear_regression_metadata.json",
    )

    # Save Random Forest
    rf_model = results["random_forest"]["model"]
    rf_metrics = results["random_forest"]["metrics"]
    save_model(
        rf_model,
        rf_metrics,
        model_name="random_forest.pkl",
        metadata_name="random_forest_metadata.json",
    )

    # Save XGBoost
    xgb_model = results["xgboost"]["model"]
    xgb_metrics = results["xgboost"]["metrics"]
    xgb_model_name = model_config.get("model_name", "xgboost_reliance.pkl")
    xgb_metadata_name = model_config.get("metadata_name", "training_metadata.json")
    save_model(
        xgb_model,
        xgb_metrics,
        model_name=xgb_model_name,
        metadata_name=xgb_metadata_name,
    )

    # ------------------------------------------------------------------
    # Step 7: Verify models can be loaded
    # ------------------------------------------------------------------
    logger.info("\n[Step 7/7] Verifying models can be loaded...")
    for model_file in ["baseline_model.pkl", "linear_regression.pkl",
                        "random_forest.pkl", xgb_model_name]:
        loaded = load_model(model_file)
        logger.info(f"  Loaded {model_file}: {type(loaded).__name__}")

    logger.info("\n" + "=" * 60)
    logger.info("Phase 6 completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()