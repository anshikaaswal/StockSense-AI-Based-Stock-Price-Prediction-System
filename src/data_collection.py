"""
Data Collection Module for StockSense.

This module is responsible for downloading historical stock market data
for Reliance Industries Limited (RELIANCE.NS) from Yahoo Finance using
the yfinance library. It also validates the downloaded data and saves
it to the raw data directory.

Functions:
    download_stock_data: Downloads 5 years of daily historical data.
    validate_stock_data: Validates the downloaded DataFrame.
    save_stock_data: Saves the validated data to a CSV file.
"""

import logging
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import yfinance as yf

from src.utils import setup_logging

logger = setup_logging(__name__)

# Project root directory (two levels up from this file: src/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directory and file paths for raw data storage
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_FILE = RAW_DATA_DIR / "reliance_stock_data.csv"

# Configuration constants
TICKER = "RELIANCE.NS"
PERIOD = "5y"          # Five years of historical data
INTERVAL = "1d"        # Daily interval
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_stock_data(
    ticker: str = TICKER,
    start_date: str = None,
    end_date: str = None,
) -> pd.DataFrame:
    """
    Download historical stock data for a given ticker from Yahoo Finance.

    By default downloads five years of daily historical data for RELIANCE.NS
    using the module-level PERIOD setting. When start_date and/or end_date are
    provided, those dates are used instead of PERIOD to define the range.

    Uses yfinance with auto_adjust=False to preserve the original OHLCV values
    without adjustment for corporate actions (splits, dividends).

    Handles the case where yfinance returns a MultiIndex column structure by
    flattening it to a single-level column index.

    Args:
        ticker: The stock ticker symbol to download. Defaults to module TICKER.
        start_date: Optional start date string (YYYY-MM-DD). When provided with
            end_date, overrides PERIOD-based download.
        end_date: Optional end date string (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The downloaded historical stock data with Date as the index
                      and OHLCV columns.

    Raises:
        Exception: If the download fails due to network issues or if no data
                   is returned for the ticker.
    """
    try:
        if start_date or end_date:
            logger.info(
                f"Downloading data for {ticker} from {start_date or 'the beginning'} "
                f"to {end_date or 'the present'}..."
            )
            data = yf.download(
                tickers=ticker,
                start=start_date,
                end=end_date,
                interval=INTERVAL,
                auto_adjust=False,
                progress=False,
            )
        else:
            logger.info(f"Downloading {PERIOD} of {INTERVAL} data for {ticker}...")
            data = yf.download(
                tickers=ticker,
                period=PERIOD,
                interval=INTERVAL,
                auto_adjust=False,
                progress=False,
            )

        # Check if the download returned an empty DataFrame
        if data.empty:
            raise ValueError(
                f"No data was downloaded for ticker '{ticker}'. "
                "Please check the ticker symbol and your internet connection."
            )

        # yfinance sometimes returns a MultiIndex column structure (e.g., when
        # multiple tickers are requested). Flatten it to a single-level index
        # so the DataFrame is easier to work with.
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Ensure the index is named "Date" for clarity
        data.index.name = "Date"

        logger.info(f"Successfully downloaded {len(data)} records for {ticker}.")
        return data

    except Exception as exc:
        logger.error(f"Failed to download data for {ticker}: {exc}")
        raise


def validate_stock_data(data: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate the downloaded stock data before saving.

    Performs the following checks and reports any issues found:
        1. DataFrame is not empty.
        2. All required OHLCV columns are present.
        3. No missing values in the required columns.
        4. No duplicate dates in the index.
        5. Dates are sorted in ascending order.
        6. All required columns have numeric data types.

    This function does NOT modify or remove any records. It only reports
    issues so the caller can decide how to handle them.

    Args:
        data: The DataFrame containing the downloaded stock data.

    Returns:
        Tuple[bool, List[str]]: A tuple where:
            - The first element is True if all checks pass, False otherwise.
            - The second element is a list of human-readable issue messages
              (empty if validation passes).
    """
    issues: List[str] = []

    # ------------------------------------------------------------------
    # Check 1: DataFrame is not empty
    # ------------------------------------------------------------------
    if data.empty:
        issues.append("Validation failed: The DataFrame is empty. No data to validate.")
        return False, issues

    # ------------------------------------------------------------------
    # Check 2: Required OHLCV columns are present
    # ------------------------------------------------------------------
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing_columns:
        issues.append(
            f"Validation failed: Missing required columns: {missing_columns}. "
            f"Available columns: {list(data.columns)}"
        )

    # ------------------------------------------------------------------
    # Check 3: Check for missing values in required columns
    # ------------------------------------------------------------------
    if not missing_columns:
        for column in REQUIRED_COLUMNS:
            missing_count = int(data[column].isna().sum())
            if missing_count > 0:
                issues.append(
                    f"Validation failed: Column '{column}' has {missing_count} missing value(s)."
                )

    # ------------------------------------------------------------------
    # Check 4: Check for duplicate dates in the index
    # ------------------------------------------------------------------
    duplicate_count = int(data.index.duplicated().sum())
    if duplicate_count > 0:
        issues.append(
            f"Validation failed: Found {duplicate_count} duplicate date(s) in the index."
        )

    # ------------------------------------------------------------------
    # Check 5: Check whether dates are sorted in ascending order
    # ------------------------------------------------------------------
    if not data.index.is_monotonic_increasing:
        issues.append(
            "Validation failed: Dates are not sorted in ascending order. "
            "Please sort the index before proceeding."
        )

    # ------------------------------------------------------------------
    # Check 6: Check that required columns have numeric data types
    # ------------------------------------------------------------------
    if not missing_columns:
        for column in REQUIRED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(data[column]):
                issues.append(
                    f"Validation failed: Column '{column}' is not numeric. "
                    f"Current dtype: {data[column].dtype}"
                )

    is_valid = len(issues) == 0
    return is_valid, issues


def save_stock_data(data: pd.DataFrame) -> Path:
    """
    Save the original downloaded dataset to data/raw/reliance_stock_data.csv.

    The destination directory is created automatically if it does not exist.
    The original data is saved as-is without modification. This function does
    not perform any validation; it assumes validation has already been done
    by validate_stock_data().

    Args:
        data: The DataFrame containing the validated stock data.

    Returns:
        Path: The full path to the saved CSV file.
    """
    # Create the destination directory if it does not exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save the DataFrame to CSV. index=True writes the Date index to the file.
    data.to_csv(RAW_DATA_FILE)

    logger.info(f"Data saved successfully to {RAW_DATA_FILE} ({len(data)} records).")
    return RAW_DATA_FILE