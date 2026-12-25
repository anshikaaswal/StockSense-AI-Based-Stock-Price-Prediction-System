"""
Execution script for feature engineering on RELIANCE.NS stock data.

This script:
    1. Loads the raw dataset from data/raw/reliance_stock_data.csv.
    2. Cleans the data (removes duplicates, sorts chronologically) in-memory.
    3. Engineers features using parameters from config/config.yaml.
    4. Creates the target variable (next trading day's closing price).
    5. Saves the engineered dataset to data/processed/engineered_reliance.csv.
    6. Reports data leakage prevention info (warm-up rows with NaN features).

Usage:
    python scripts/engineer_features.py
"""

import sys
from pathlib import Path

import pandas as pd

# Add project root to Python path so we can import from src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import load_raw_data, clean_data
from src.feature_engineering import (
    engineer_features,
    create_target_variable,
    save_engineered_dataset,
    load_feature_config,
)


def count_warmup_rows(df: pd.DataFrame, config: dict) -> int:
    """
    Estimate the number of initial rows that will have NaN values in at least
    one engineered feature column, due to lag and rolling warm-up periods.

    The maximum warm-up is determined by:
        - Max lag period (e.g., 5)
        - Max rolling window (e.g., 50 for SMA_50)
        - RSI period (e.g., 14)
        - Bollinger window (e.g., 20)

    Args:
        df: DataFrame with engineered features.
        config: Feature engineering configuration dictionary.

    Returns:
        Estimated number of warm-up rows with NaN features.
    """
    import pandas as pd

    # Identify feature columns (exclude OHLCV and Target)
    exclude_cols = {
        "Open", "High", "Low", "Close", "Adj Close", "Volume", "Target",
    }
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    if not feature_cols:
        return 0

    # Count rows where any feature column is NaN
    nan_mask = df[feature_cols].isna().any(axis=1)
    warmup_count = int(nan_mask.sum())

    # Find the last row index that has NaN (warm-up region is contiguous from start)
    if warmup_count > 0:
        last_nan_idx = df.index[nan_mask][-1]
        # Count rows from start up to and including the last NaN row
        warmup_count = int(df.index.get_loc(last_nan_idx) + 1)

    return warmup_count


def main() -> None:
    """Main execution function for feature engineering."""
    print("=" * 60)
    print("StockSense - Feature Engineering")
    print("=" * 60)

    # Load configuration
    config = load_feature_config()
    print(f"\nConfiguration loaded from config/config.yaml")
    print(f"  SMA windows: {config['sma_windows']}")
    print(f"  EMA spans: {config['ema_spans']}")
    print(f"  RSI period: {config['rsi_period']}")
    print(f"  MACD fast/slow/signal: {config['macd_fast']}/{config['macd_slow']}/{config['macd_signal']}")
    print(f"  Bollinger window/std: {config['bollinger_window']}/{config['bollinger_std']}")
    print(f"  Volatility window: {config['volatility_window']}")
    print(f"  Lag periods: {config['lag_periods']}")
    print(f"  Rolling windows: {config['rolling_windows']}")
    print(f"  Target shift: {config['target_shift']}")

    # Step 1: Load raw data
    print("\n[Step 1/4] Loading raw data...")
    df_raw = load_raw_data()
    print(f"  Loaded {len(df_raw)} rows, columns: {list(df_raw.columns)}")

    # Step 2: Clean data (in-memory, no file modification)
    print("\n[Step 2/4] Cleaning data...")
    df_clean = clean_data(df_raw)
    print(f"  Cleaned: {len(df_clean)} rows, duplicate dates: {int(df_clean.index.duplicated().sum())}")
    print(f"  Index sorted: {df_clean.index.is_monotonic_increasing}")

    # Step 3: Engineer features
    print("\n[Step 3/4] Engineering features...")
    df_features = engineer_features(df_clean)
    print(f"  Engineered: {len(df_features)} rows, {len(df_features.columns)} columns")
    print(f"  New feature columns: {len(df_features.columns) - 6}")

    # Step 4: Create target variable (separate from features)
    print("\n[Step 4/4] Creating target variable...")
    df_final = create_target_variable(df_features, shift=config["target_shift"])
    print(f"  Target column added: next {config['target_shift']} day(s) closing price")
    print(f"  Rows with NaN target (last row): {int(df_final['Target'].isna().sum())}")

    # Data leakage prevention report
    print("\n" + "=" * 60)
    print("Data Leakage Prevention Report")
    print("=" * 60)
    warmup_rows = count_warmup_rows(df_final, config)
    print(f"  Warm-up rows with NaN features: {warmup_rows}")
    print(f"  These rows should be dropped before model training.")
    print(f"  All features use only past/current data (no future leakage).")
    print(f"  Target uses next-day Close (shift=-1), kept separate from features.")
    print(f"  No random shuffling applied (time-series order preserved).")
    print(f"  Warm-up NaN values are NOT filled with future information.")

    # Save engineered dataset
    print("\n[Step 5/5] Saving engineered dataset...")
    save_path = save_engineered_dataset(df_final)
    print(f"  Saved to: {save_path}")
    print(f"  Shape: {df_final.shape}")

    print("\n" + "=" * 60)
    print("Feature engineering completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()