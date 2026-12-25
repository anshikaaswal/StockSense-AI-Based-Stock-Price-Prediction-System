"""
Feature Engineering Module
==========================

Responsible for creating technical indicators, lag features,
rolling statistics, and the target variable (next day closing price).

All feature engineering parameters are read from config/config.yaml
so that the pipeline can be tuned without modifying code.

Output:
    Feature matrix X and target vector y ready for model training.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import (
    setup_logging,
    ensure_dir,
    PROCESSED_DATA_DIR,
    CONFIG_DIR,
    load_config,
)

logger = setup_logging(__name__)

# Default configuration values (used if config file is missing or a key is absent)
DEFAULT_CONFIG = {
    "sma_windows": [5, 10, 20, 50],
    "ema_spans": [12, 26],
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bollinger_window": 20,
    "bollinger_std": 2,
    "volatility_window": 10,
    "lag_periods": [1, 2, 3, 5],
    "rolling_windows": [5, 10, 20],
    "target_shift": 1,
}


def load_feature_config(config_path: Optional[Path] = None) -> dict:
    """
    Load feature engineering parameters from config/config.yaml.

    Falls back to DEFAULT_CONFIG values if the file is missing or a key is absent.

    Args:
        config_path: Path to the YAML configuration file.
                     Defaults to config/config.yaml relative to project root.

    Returns:
        Dictionary of feature engineering parameters.
    """
    if config_path is None:
        config_path = CONFIG_DIR / "config.yaml"

    config = {}
    if config_path.exists():
        full_config = load_config(config_path)
        config = full_config.get("feature_engineering", {})

    # Merge with defaults so missing keys don't break the pipeline
    merged = DEFAULT_CONFIG.copy()
    merged.update(config)
    return merged


def add_technical_indicators(
    df: pd.DataFrame,
    sma_windows: Optional[list] = None,
    ema_spans: Optional[list] = None,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    bollinger_window: int = 20,
    bollinger_std: float = 2.0,
    volatility_window: int = 10,
) -> pd.DataFrame:
    """
    Add technical indicator features to the DataFrame.

    Indicators added:
        - SMA_{w}: Simple Moving Averages for each window in sma_windows
        - EMA_{span}: Exponential Moving Averages for each span in ema_spans
        - RSI_{period}: Relative Strength Index
        - MACD: Moving Average Convergence Divergence
        - MACD_Signal: Signal line (EMA of MACD)
        - BB_Upper, BB_Lower: Bollinger Bands
        - Volatility: Rolling standard deviation of daily returns

    All calculations use only past and current data (no future information).
    Warm-up NaN values are intentionally left unfilled to avoid data leakage.

    Args:
        df: DataFrame with OHLCV columns and Date index.
        sma_windows: List of SMA window sizes. Defaults to config value.
        ema_spans: List of EMA spans. Defaults to config value.
        rsi_period: RSI calculation period. Defaults to config value.
        macd_fast: MACD fast EMA span. Defaults to config value.
        macd_slow: MACD slow EMA span. Defaults to config value.
        macd_signal: MACD signal line EMA span. Defaults to config value.
        bollinger_window: Bollinger Bands rolling window. Defaults to config value.
        bollinger_std: Number of standard deviations for Bollinger Bands.
        volatility_window: Rolling window for volatility calculation.

    Returns:
        DataFrame with technical indicator columns added.
    """
    df = df.copy()

    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain 'Close' column")

    if sma_windows is None:
        sma_windows = DEFAULT_CONFIG["sma_windows"]
    if ema_spans is None:
        ema_spans = DEFAULT_CONFIG["ema_spans"]

    # Simple Moving Averages (SMA)
    # Purpose: Smooth price data to identify trend direction.
    # Calculation: Mean of Close over the past `window` periods.
    # Pandas: df["Close"].rolling(window=w).mean()
    # Why it helps: Trends often persist; SMA captures directional bias.
    # Limitation: Lagging indicator — reacts to price changes after they occur.
    for window in sma_windows:
        df[f"SMA_{window}"] = df["Close"].rolling(window=window, min_periods=1).mean()

    # Exponential Moving Averages (EMA)
    # Purpose: Similar to SMA but gives more weight to recent prices.
    # Calculation: Exponentially weighted mean with given span.
    # Pandas: df["Close"].ewm(span=s, adjust=False).mean()
    # Why it helps: More responsive to recent price changes than SMA.
    # Limitation: Still lagging; can produce false signals in choppy markets.
    for span in ema_spans:
        df[f"EMA_{span}"] = df["Close"].ewm(span=span, adjust=False).mean()

    # Relative Strength Index (RSI)
    # Purpose: Momentum oscillator measuring speed and magnitude of price changes.
    # Calculation: RSI = 100 - (100 / (1 + RS)), where RS = avg_gain / avg_loss.
    # Pandas: df["Close"].diff(), then rolling means of gains/losses.
    # Why it helps: Identifies overbought (>70) and oversold (<30) conditions.
    # Limitation: Can remain extreme during strong trends; warm-up NaN values remain.
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    df[f"RSI_{rsi_period}"] = 100 - (100 / (1 + rs))
    # NOTE: Warm-up NaN values are intentionally NOT filled to prevent data leakage.

    # Moving Average Convergence Divergence (MACD)
    # Purpose: Trend-following momentum indicator showing relationship between EMAs.
    # Calculation: MACD = EMA_fast - EMA_slow; Signal = EMA(MACD, span=signal).
    # Pandas: Subtraction of EMA columns, then .ewm(span=signal).mean().
    # Why it helps: MACD crossovers can signal trend changes.
    # Limitation: Lagging; prone to whipsaws in sideways markets.
    df["MACD"] = df[f"EMA_{macd_fast}"] - df[f"EMA_{macd_slow}"]
    df["MACD_Signal"] = df["MACD"].ewm(span=macd_signal, adjust=False).mean()

    # Bollinger Bands
    # Purpose: Volatility bands placed above and below a moving average.
    # Calculation: Middle = SMA(window); Upper = Middle + std*std_dev; Lower = Middle - std*std_dev.
    # Pandas: rolling mean and rolling std of Close.
    # Why it helps: Band width reflects volatility; price touching bands can signal reversals.
    # Limitation: Bands are based on historical volatility, not predictive of direction.
    df[f"BB_Middle"] = df["Close"].rolling(window=bollinger_window, min_periods=1).mean()
    bb_std = df["Close"].rolling(window=bollinger_window, min_periods=1).std()
    df["BB_Upper"] = df[f"BB_Middle"] + (bb_std * bollinger_std)
    df["BB_Lower"] = df[f"BB_Middle"] - (bb_std * bollinger_std)

    # Volatility
    # Purpose: Measure of price dispersion (risk) over a rolling window.
    # Calculation: Rolling standard deviation of daily percentage returns.
    # Pandas: df["Close"].pct_change(), then rolling std.
    # Why it helps: High volatility often precedes large price moves.
    # Limitation: Backward-looking; does not predict direction of move.
    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Daily_Return"].rolling(window=volatility_window, min_periods=1).std()

    logger.info("Technical indicators added successfully")
    return df


def add_lag_features(
    df: pd.DataFrame,
    lags: Optional[list] = None,
) -> pd.DataFrame:
    """
    Add lag features for the Close price.

    Lag features represent previous trading days' closing prices.
    They use only past information (shift forward in time), preventing data leakage.

    Args:
        df: DataFrame with Close column.
        lags: List of lag periods to create. Defaults to config value [1, 2, 3, 5].

    Returns:
        DataFrame with lag feature columns.
    """
    df = df.copy()

    if lags is None:
        lags = DEFAULT_CONFIG["lag_periods"]

    # Lag Features
    # Purpose: Capture short-term price momentum and autocorrelation.
    # Calculation: Close price shifted forward by `lag` periods (past values).
    # Pandas: df["Close"].shift(lag)
    # Why it helps: Stock prices often exhibit serial correlation; past prices
    #   are informative about near-future prices.
    # Limitation: Only captures lagged price information, not volume or volatility.
    for lag in lags:
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)

    logger.info(f"Lag features added: {lags}")
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: Optional[list] = None,
) -> pd.DataFrame:
    """
    Add rolling window statistics for Close price.

    Each window produces a rolling mean and rolling standard deviation.
    All calculations use only past and current data.

    Args:
        df: DataFrame with Close column.
        windows: List of rolling window sizes. Defaults to config value [5, 10, 20].

    Returns:
        DataFrame with rolling feature columns.
    """
    df = df.copy()

    if windows is None:
        windows = DEFAULT_CONFIG["rolling_windows"]

    # Rolling Statistics
    # Purpose: Capture local trends and volatility over different time scales.
    # Calculation: Rolling mean and rolling standard deviation of Close.
    # Pandas: df["Close"].rolling(window=w).mean() and .std()
    # Why it helps: Short-term averages smooth noise; rolling std captures volatility regimes.
    # Limitation: Rolling windows include the current period, so the most recent
    #   value influences its own feature (minimal leakage but worth noting).
    for window in windows:
        df[f"Close_RollingMean_{window}"] = df["Close"].rolling(
            window=window, min_periods=1
        ).mean()
        df[f"Close_RollingStd_{window}"] = df["Close"].rolling(
            window=window, min_periods=1
        ).std()

    logger.info(f"Rolling features added: {windows}")
    return df


def create_target_variable(
    df: pd.DataFrame,
    shift: Optional[int] = None,
) -> pd.DataFrame:
    """
    Create the target variable: next trading day's closing price.

    The target is created by shifting Close backward (negative shift), so each row's
    target is the Close price of the *next* trading day. This uses future information
    and is therefore kept separate from features — it is the label to predict,
    never an input feature.

    Args:
        df: DataFrame with Close column.
        shift: Number of periods to shift for target (1 = next day).
               Defaults to config value.

    Returns:
        DataFrame with 'Target' column added.
    """
    if shift is None:
        shift = DEFAULT_CONFIG["target_shift"]

    df = df.copy()
    df["Target"] = df["Close"].shift(-shift)
    logger.info(f"Target variable created (next {shift} day(s) closing price)")
    return df


def prepare_features_target(
    df: pd.DataFrame,
    feature_columns: Optional[list] = None,
    target_column: str = "Target",
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into feature matrix X and target vector y,
    dropping rows with missing values.

    Args:
        df: DataFrame with features and target.
        feature_columns: List of feature column names. If None, uses all
                         columns except target and OHLCV.
        target_column: Name of the target column.

    Returns:
        Tuple of (X, y) with no NaN values.
    """
    df = df.copy()

    df = df.dropna(subset=[target_column])

    if feature_columns is None:
        exclude_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", target_column]
        feature_columns = [col for col in df.columns if col not in exclude_cols]

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    valid_idx = X.notna().all(axis=1)
    X = X[valid_idx]
    y = y[valid_idx]

    logger.info(f"Features: {len(feature_columns)} columns, Samples: {len(X)}")
    return X, y


def save_feature_data(
    X: pd.DataFrame,
    y: pd.Series,
    feature_filename: str = "features.csv",
    target_filename: str = "target.csv",
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Save feature matrix and target vector to CSV files.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        feature_filename: Filename for features.
        target_filename: Filename for target.
        output_dir: Output directory.

    Returns:
        Tuple of (feature_path, target_path).
    """
    if output_dir is None:
        output_dir = PROCESSED_DATA_DIR

    ensure_dir(output_dir)

    feature_path = output_dir / feature_filename
    target_path = output_dir / target_filename

    X.to_csv(feature_path)
    y.to_csv(target_path, header=[target_filename.replace(".csv", "")])

    logger.info(f"Features saved to {feature_path} ({X.shape})")
    logger.info(f"Target saved to {target_path} ({y.shape})")

    return feature_path, target_path


def engineer_features(
    df: pd.DataFrame,
    config_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Orchestrate the full feature engineering pipeline.

    Applies all feature engineering steps in sequence using parameters from
    config/config.yaml:

        1. Technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, Volatility)
        2. Lag features for Close price
        3. Rolling statistics (mean and std) for Close price

    The target variable is NOT created here — it is kept as a separate step
    via create_target_variable() to avoid accidental leakage into features.

    All calculations use only past and current data. No rows are dropped;
    warm-up NaN values from lag/rolling calculations remain as NaN.

    Args:
        df: Cleaned DataFrame with OHLCV columns and Date index.
        config_path: Path to the YAML configuration file. Defaults to
                     config/config.yaml.

    Returns:
        DataFrame with all engineered feature columns added (no Target column).
    """
    # Load configuration parameters
    config = load_feature_config(config_path)

    # Step 1: Technical indicators
    df = add_technical_indicators(
        df,
        sma_windows=config["sma_windows"],
        ema_spans=config["ema_spans"],
        rsi_period=config["rsi_period"],
        macd_fast=config["macd_fast"],
        macd_slow=config["macd_slow"],
        macd_signal=config["macd_signal"],
        bollinger_window=config["bollinger_window"],
        bollinger_std=config["bollinger_std"],
        volatility_window=config["volatility_window"],
    )

    # Step 2: Lag features
    df = add_lag_features(df, lags=config["lag_periods"])

    # Step 3: Rolling statistics
    df = add_rolling_features(df, windows=config["rolling_windows"])

    logger.info(
        f"Feature engineering complete. Total columns: {len(df.columns)} "
        f"(original: 6, engineered: {len(df.columns) - 6})"
    )
    return df


def save_engineered_dataset(
    df: pd.DataFrame,
    filename: str = "engineered_reliance.csv",
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Save the full engineered dataset (features + target) to a CSV file.

    This preserves the complete DataFrame including the Target column and all
    original OHLCV columns, for inspection and downstream use.

    Args:
        df: DataFrame with engineered features and Target column.
        filename: Output filename. Defaults to "engineered_reliance.csv".
        output_dir: Output directory. Defaults to data/processed/.

    Returns:
        Path to the saved CSV file.
    """
    if output_dir is None:
        output_dir = PROCESSED_DATA_DIR

    ensure_dir(output_dir)

    file_path = output_dir / filename
    df.to_csv(file_path)

    logger.info(f"Engineered dataset saved to {file_path} ({df.shape})")
    return file_path