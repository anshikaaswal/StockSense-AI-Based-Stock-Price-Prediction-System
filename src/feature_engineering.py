"""
Feature Engineering Module
==========================

Responsible for creating technical indicators, lag features,
rolling statistics, and the target variable (next day closing price).

Output:
    Feature matrix X and target vector y ready for model training.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import setup_logging, ensure_dir, PROCESSED_DATA_DIR

logger = setup_logging(__name__)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicator features to the DataFrame.

    Indicators added:
        - SMA_5, SMA_10, SMA_20, SMA_50: Simple Moving Averages
        - EMA_12, EMA_26: Exponential Moving Averages
        - RSI_14: Relative Strength Index
        - MACD, MACD_Signal: Moving Average Convergence Divergence
        - BB_Upper, BB_Lower: Bollinger Bands
        - Volatility: Rolling standard deviation of returns

    Args:
        df: DataFrame with OHLCV columns and Date index.

    Returns:
        DataFrame with technical indicator columns added.
    """
    df = df.copy()

    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain 'Close' column")

    for window in [5, 10, 20, 50]:
        df[f"SMA_{window}"] = df["Close"].rolling(window=window, min_periods=1).mean()

    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))
    df["RSI_14"] = df["RSI_14"].fillna(50)

    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["BB_Middle"] = df["Close"].rolling(window=20, min_periods=1).mean()
    bb_std = df["Close"].rolling(window=20, min_periods=1).std()
    df["BB_Upper"] = df["BB_Middle"] + (bb_std * 2)
    df["BB_Lower"] = df["BB_Middle"] - (bb_std * 2)

    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Daily_Return"].rolling(window=10, min_periods=1).std()

    logger.info("Technical indicators added successfully")
    return df


def add_lag_features(df: pd.DataFrame, lags: list = [1, 2, 3, 5]) -> pd.DataFrame:
    """
    Add lag features for the Close price.

    Args:
        df: DataFrame with Close column.
        lags: List of lag periods to create.

    Returns:
        DataFrame with lag feature columns.
    """
    df = df.copy()

    for lag in lags:
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)

    logger.info(f"Lag features added: {lags}")
    return df


def add_rolling_features(df: pd.DataFrame, windows: list = [5, 10, 20]) -> pd.DataFrame:
    """
    Add rolling window statistics for Close price.

    Args:
        df: DataFrame with Close column.
        windows: List of rolling window sizes.

    Returns:
        DataFrame with rolling feature columns.
    """
    df = df.copy()

    for window in windows:
        df[f"Close_RollingMean_{window}"] = df["Close"].rolling(window=window, min_periods=1).mean()
        df[f"Close_RollingStd_{window}"] = df["Close"].rolling(window=window, min_periods=1).std()

    logger.info(f"Rolling features added: {windows}")
    return df


def create_target_variable(df: pd.DataFrame, shift: int = 1) -> pd.DataFrame:
    """
    Create the target variable: next trading day's closing price.

    Args:
        df: DataFrame with Close column.
        shift: Number of periods to shift for target (1 = next day).

    Returns:
        DataFrame with 'Target' column added.
    """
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