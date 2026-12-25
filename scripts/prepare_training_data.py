"""
Phase 5: Target Variable Creation and Train-Test Split
======================================================

Executes Phase 5 of the StockSense pipeline:
    1. Loads the engineered dataset from Phase 4.
    2. Creates the target variable (next trading day's closing price).
    3. Separates features (X) and target (y).
    4. Validates and cleans NaN/infinite values.
    5. Performs a chronological train-test split.
    6. Saves X_train, X_test, y_train, y_test to data/processed/.
    7. Validates and reports dataset statistics.

Usage:
    python scripts/prepare_training_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to Python path so we can import from src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import split_train_test
from src.feature_engineering import (
    create_target_variable,
    prepare_features_target,
    load_feature_config,
)
from src.utils import (
    setup_logging,
    ensure_dir,
    PROCESSED_DATA_DIR,
    CONFIG_DIR,
    load_config,
)

logger = setup_logging(__name__)


def load_processing_config(config_path: Path = None) -> dict:
    """
    Load preprocessing parameters from config/config.yaml.

    Reads test_size and shuffle settings for the train-test split.

    Args:
        config_path: Path to the YAML configuration file.
                     Defaults to config/config.yaml.

    Returns:
        Dictionary of preprocessing parameters.
    """
    if config_path is None:
        config_path = CONFIG_DIR / "config.yaml"

    config = {}
    if config_path.exists():
        full_config = load_config(config_path)
        config = full_config.get("preprocessing", {})

    return config


def check_data_quality(X: pd.DataFrame, y: pd.Series, label: str) -> dict:
    """
    Check a feature/target split for NaN and infinite values.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        label: Label for log messages (e.g., "training", "testing").

    Returns:
        Dictionary with quality metrics: has_nan, has_inf, nan_count, inf_count.
    """
    x_nan = int(X.isna().sum().sum())
    y_nan = int(y.isna().sum())
    x_inf = int(np.isinf(X.select_dtypes(include=[np.number])).sum().sum())
    y_inf = int(np.isinf(y).sum()) if hasattr(y, "dtype") and pd.api.types.is_numeric_dtype(y) else 0

    result = {
        "label": label,
        "rows": len(X),
        "nan_count": x_nan + y_nan,
        "inf_count": x_inf + y_inf,
        "has_nan": (x_nan + y_nan) > 0,
        "has_inf": (x_inf + y_inf) > 0,
    }

    logger.info(
        f"{label.capitalize()} data quality: {result['rows']} rows, "
        f"NaN={result['nan_count']}, Inf={result['inf_count']}"
    )
    return result


def validate_chronological_order(train_dates: pd.DatetimeIndex,
                                  test_dates: pd.DatetimeIndex) -> bool:
    """
    Verify that all training dates precede all testing dates.

    Args:
        train_dates: DatetimeIndex of training observations.
        test_dates: DatetimeIndex of testing observations.

    Returns:
        True if chronological ordering is preserved (all train < all test).
    """
    is_chronological = train_dates.max() <= test_dates.min()
    logger.info(
        f"Chronological order check: train_max={train_dates.max()}, "
        f"test_min={test_dates.min()}, preserved={is_chronological}"
    )
    return is_chronological


def validate_index_alignment(X: pd.DataFrame, y: pd.Series, label: str) -> bool:
    """
    Verify that X and y share the same index.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        label: Label for log messages.

    Returns:
        True if indices match exactly.
    """
    indices_match = X.index.equals(y.index)
    logger.info(f"{label} index alignment: match={indices_match}")
    return indices_match


def main() -> None:
    """Main execution function for Phase 5: Target Creation and Train-Test Split."""
    logger.info("=" * 60)
    logger.info("StockSense - Phase 5: Target Creation and Train-Test Split")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Load configuration
    # ------------------------------------------------------------------
    feat_config = load_feature_config()
    proc_config = load_processing_config()

    target_shift = feat_config.get("target_shift", 1)
    test_size = proc_config.get("test_size", 0.2)
    shuffle = proc_config.get("shuffle", False)

    logger.info(f"Configuration: target_shift={target_shift}, "
                f"test_size={test_size}, shuffle={shuffle}")

    # ------------------------------------------------------------------
    # Step 1: Load engineered dataset from Phase 4
    # ------------------------------------------------------------------
    logger.info("\n[Step 1/5] Loading engineered dataset...")
    engineered_path = PROCESSED_DATA_DIR / "engineered_reliance.csv"

    if not engineered_path.exists():
        raise FileNotFoundError(
            f"Engineered dataset not found: {engineered_path}. "
            "Run scripts/engineer_features.py first (Phase 4)."
        )

    df = pd.read_csv(engineered_path, index_col="Date", parse_dates=True)
    logger.info(f"Loaded engineered dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    logger.info(f"Date range: {df.index.min()} to {df.index.max()}")

    # ------------------------------------------------------------------
    # Step 2: Create target variable (next trading day's closing price)
    # ------------------------------------------------------------------
    logger.info("\n[Step 2/5] Creating target variable...")

    # Conceptual example of shift():
    #   df = pd.DataFrame({"Close": [100, 101, 102, 103]},
    #                     index=pd.date_range("2024-01-01", periods=4))
    #   df["Target"] = df["Close"].shift(-1)
    #   Result: Target = [101, 102, 103, NaN]
    #   Row 0 (2024-01-01): target = Close of 2024-01-02 = 101
    #   Row 3 (2024-01-04): target = NaN (no next day available)

    df = create_target_variable(df, shift=target_shift)
    logger.info(f"Target created using shift={target_shift}")
    logger.info(f"Target NaN count: {int(df['Target'].isna().sum())} "
                f"(last {target_shift} row(s) have no next-day target)")

    # ------------------------------------------------------------------
    # Step 3: Prepare features (X) and target (y)
    # ------------------------------------------------------------------
    logger.info("\n[Step 3/5] Preparing features (X) and target (y)...")

    X, y = prepare_features_target(
        df,
        target_column="Target",
    )

    logger.info(f"Features: {len(X.columns)} columns, Samples: {len(X)}")
    logger.info(f"Feature columns: {list(X.columns)}")
    logger.info(f"Target column: {y.name}")

    # ------------------------------------------------------------------
    # Step 4: Validate data quality (NaN / infinite values)
    # ------------------------------------------------------------------
    logger.info("\n[Step 4/5] Validating data quality...")

    # Check data quality on the combined pre-split data
    pre_split_quality = check_data_quality(X, y, "pre-split")

    # Check for infinite values explicitly
    numeric_X = X.select_dtypes(include=[np.number])
    inf_in_X = int(np.isinf(numeric_X).sum().sum())
    inf_in_y = int(np.isinf(y).sum()) if pd.api.types.is_numeric_dtype(y) else 0
    if inf_in_X > 0 or inf_in_y > 0:
        logger.warning(f"Infinite values found: X={inf_in_X}, y={inf_in_y}")
    else:
        logger.info("No infinite values detected in X or y.")

    # ------------------------------------------------------------------
    # Step 5: Chronological train-test split
    # ------------------------------------------------------------------
    logger.info("\n[Step 5/5] Performing chronological train-test split...")

    # Conceptual example of chronological split:
    #   Data sorted by date: [D1, D2, D3, ..., D100]
    #   test_size=0.2 → n_test = 20
    #   Train: D1..D80 (first 80% chronologically)
    #   Test: D81..D100 (last 20% chronologically)
    #   All training dates precede all testing dates — no future leakage.

    # Combine X and y for splitting, then separate afterward
    combined = pd.concat([X, y], axis=1)
    train_df, test_df = split_train_test(
        combined,
        test_size=test_size,
        shuffle=shuffle,
    )

    X_train = train_df[X.columns].copy()
    y_train = train_df[y.name].copy()
    X_test = test_df[X.columns].copy()
    y_test = test_df[y.name].copy()

    logger.info(f"Training set: {len(X_train)} observations")
    logger.info(f"Testing set: {len(X_test)} observations")
    logger.info(f"Total usable: {len(X_train) + len(X_test)} observations")

    # ------------------------------------------------------------------
    # Validation report
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("Phase 5 Validation Report")
    logger.info("=" * 60)

    # Total usable observations
    total_usable = len(X_train) + len(X_test)
    logger.info(f"1. Total usable observations: {total_usable}")

    # Train/test counts
    logger.info(f"2. Training observations: {len(X_train)}")
    logger.info(f"3. Testing observations: {len(X_test)}")

    # Date ranges
    logger.info(f"4. Training date range: {X_train.index.min()} to {X_train.index.max()}")
    logger.info(f"   Testing date range: {X_test.index.min()} to {X_test.index.max()}")

    # NaN/Inf check post-split
    train_quality = check_data_quality(X_train, y_train, "training")
    test_quality = check_data_quality(X_test, y_test, "testing")

    # Chronological ordering preserved?
    chronological_ok = validate_chronological_order(
        X_train.index, X_test.index
    )

    # Index alignment between X and y?
    train_aligned = validate_index_alignment(X_train, y_train, "training")
    test_aligned = validate_index_alignment(X_test, y_test, "testing")

    # Summary
    all_checks = [
        chronological_ok,
        train_aligned,
        test_aligned,
        not train_quality["has_nan"],
        not train_quality["has_inf"],
        not test_quality["has_nan"],
        not test_quality["has_inf"],
    ]

    logger.info("\n" + "=" * 60)
    if all(all_checks):
        logger.info("ALL VALIDATION CHECKS PASSED")
    else:
        logger.warning("SOME VALIDATION CHECKS FAILED — review warnings above.")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 6: Save outputs
    # ------------------------------------------------------------------
    logger.info("\n[Step 6/5] Saving train-test datasets...")

    ensure_dir(PROCESSED_DATA_DIR)

    X_train_path = PROCESSED_DATA_DIR / "X_train.csv"
    X_test_path = PROCESSED_DATA_DIR / "X_test.csv"
    y_train_path = PROCESSED_DATA_DIR / "y_train.csv"
    y_test_path = PROCESSED_DATA_DIR / "y_test.csv"

    X_train.to_csv(X_train_path)
    X_test.to_csv(X_test_path)
    y_train.to_csv(y_train_path, header=[y.name])
    y_test.to_csv(y_test_path, header=[y.name])

    logger.info(f"Saved X_train to {X_train_path} ({X_train.shape})")
    logger.info(f"Saved X_test to {X_test_path} ({X_test.shape})")
    logger.info(f"Saved y_train to {y_train_path} ({len(y_train)} samples)")
    logger.info(f"Saved y_test to {y_test_path} ({len(y_test)} samples)")

    logger.info("\n" + "=" * 60)
    logger.info("Phase 5 completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()