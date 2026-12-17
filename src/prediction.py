"""
Prediction Module
=================

Responsible for loading the trained XGBoost model, processing the latest
available data, and forecasting the next trading day's closing price for
RELIANCE.NS.

Output:
    Console/log output of the predicted next-day closing price
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.data_collection import download_stock_data, load_raw_data
from src.preprocessing import clean_data
from src.feature_engineering import (
    add_technical_indicators,
    add_lag_features,
    add_rolling_features,
    create_target_variable,
    prepare_features_target,
)
from src.model_training import load_model
from src.utils import setup_logging, PROCESSED_DATA_DIR, RAW_DATA_DIR, ensure_dir

logger = setup_logging(__name__)


def prepare_latest_data(
    ticker: str = "RELIANCE.NS",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load or download the latest stock data and prepare it for prediction.

    Args:
        ticker: Stock ticker symbol.
        force_refresh: If True, re-download data from yfinance.

    Returns:
        DataFrame with features engineered for the latest available date.
    """
    if force_refresh:
        df = download_stock_data(ticker=ticker)
    else:
        try:
            df = load_raw_data(ticker=ticker)
        except FileNotFoundError:
            logger.info("No raw data found. Downloading from yfinance...")
            df = download_stock_data(ticker=ticker)

    df = clean_data(df)
    df = add_technical_indicators(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    # Drop rows with NaN values introduced by shifting/rolling
    df = df.dropna()

    return df


def predict_next_day(
    ticker: str = "RELIANCE.NS",
    model_name: str = "xgboost_reliance.pkl",
    force_refresh: bool = False,
) -> Tuple[float, pd.DataFrame]:
    """
    Predict the next trading day's closing price.

    Args:
        ticker: Stock ticker symbol.
        model_name: Filename of the trained model.
        force_refresh: If True, re-download data from yfinance.

    Returns:
        Tuple of (predicted_price, feature_dataframe).
    """
    logger.info(f"Loading trained model: {model_name}")
    model = load_model(model_name)

    logger.info("Preparing latest data for prediction...")
    df = prepare_latest_data(ticker=ticker, force_refresh=force_refresh)

    # Use the last row's features for prediction
    feature_cols = [col for col in df.columns if col not in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    X_latest = df[feature_cols].iloc[-1:]

    predicted_price = float(model.predict(X_latest)[0])
    latest_close = float(df["Close"].iloc[-1])
    latest_date = df.index[-1]

    logger.info(f"Latest close ({latest_date}): {latest_close:.2f} INR")
    logger.info(f"Predicted next-day close: {predicted_price:.2f} INR")
    logger.info(f"Expected change: {((predicted_price - latest_close) / latest_close * 100):.2f}%")

    return predicted_price, df