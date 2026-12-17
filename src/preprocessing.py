"""
Preprocessing Module for StockSense.

This module provides dataset inspection functionality for the raw stock data.
It loads the raw CSV and reports basic statistics without modifying the data.

Functions:
    load_raw_data: Loads the raw CSV from data/raw/reliance_stock_data.csv.
    inspect_data: Reports shape, columns, dtypes, records, stats, missing values, duplicates.
"""

import logging
from pathlib import Path

import pandas as pd

from src.utils import setup_logging, RAW_DATA_DIR

logger = setup_logging(__name__)

# Path to the raw data CSV file
RAW_DATA_FILE = RAW_DATA_DIR / "reliance_stock_data.csv"


def load_raw_data() -> pd.DataFrame:
    """
    Load the raw stock data from data/raw/reliance_stock_data.csv.

    The CSV was saved by src/data_collection.py with the Date index written
    as the first column. This function reads it back, setting the Date column
    as the DataFrame index and parsing it as datetime objects.

    The file path is resolved dynamically from RAW_DATA_DIR at call time so
    that the directory can be overridden (e.g., in tests).

    Returns:
        pd.DataFrame: The raw stock data with Date as the index.

    Raises:
        FileNotFoundError: If the raw CSV file does not exist.
    """
    # Resolve the file path dynamically from RAW_DATA_DIR so that
    # monkeypatching RAW_DATA_DIR in tests takes effect.
    raw_data_file = RAW_DATA_DIR / "reliance_stock_data.csv"

    # Check that the raw data file exists before attempting to read it
    if not raw_data_file.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {raw_data_file}. "
            "Run scripts/download_data.py first to download and save the data."
        )

    # index_col="Date" tells pandas to use the Date column as the row index
    # parse_dates=True tells pandas to convert the Date column to datetime objects
    data = pd.read_csv(raw_data_file, index_col="Date", parse_dates=True)

    logger.info(f"Loaded raw data from {raw_data_file} ({len(data)} records).")
    return data


def inspect_data(data: pd.DataFrame) -> None:
    """
    Print a comprehensive inspection report of the dataset.

    This function is read-only: it does not modify, clean, filter, or
    transform the input DataFrame in any way.

    Args:
        data: The DataFrame to inspect.
    """
    print("\n" + "=" * 60)
    print("DATASET INSPECTION REPORT")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Dataset shape (number of rows and columns)
    # ------------------------------------------------------------------
    print(f"\n1. Dataset Shape: {data.shape}")
    print(f"   Rows: {data.shape[0]}, Columns: {data.shape[1]}")

    # ------------------------------------------------------------------
    # 2. Column names
    # ------------------------------------------------------------------
    print("\n2. Column Names:")
    for col in data.columns:
        print(f"   - {col}")

    # ------------------------------------------------------------------
    # 3. Data types of each column
    # ------------------------------------------------------------------
    print("\n3. Data Types:")
    print(data.dtypes.to_string())

    # ------------------------------------------------------------------
    # 4. First five records (head)
    # ------------------------------------------------------------------
    print("\n4. First Five Records:")
    print(data.head().to_string())

    # ------------------------------------------------------------------
    # 5. Last five records (tail)
    # ------------------------------------------------------------------
    print("\n5. Last Five Records:")
    print(data.tail().to_string())

    # ------------------------------------------------------------------
    # 6. Descriptive statistics (count, mean, std, min, quartiles, max)
    # ------------------------------------------------------------------
    print("\n6. Descriptive Statistics:")
    print(data.describe().to_string())

    # ------------------------------------------------------------------
    # 7. Missing-value counts per column
    # ------------------------------------------------------------------
    print("\n7. Missing-Value Counts:")
    missing = data.isna().sum()
    total_missing = int(missing.sum())
    if total_missing > 0:
        print(missing.to_string())
        print(f"   Total missing values: {total_missing}")
    else:
        print("   No missing values found.")

    # ------------------------------------------------------------------
    # 8. Duplicate records (exact row duplicates across all columns)
    # ------------------------------------------------------------------
    print("\n8. Duplicate Records:")
    duplicate_count = int(data.duplicated().sum())
    if duplicate_count > 0:
        print(f"   Found {duplicate_count} duplicate row(s).")
    else:
        print("   No duplicate records found.")

    print("=" * 60 + "\n")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean stock data by removing duplicate dates and sorting chronologically.

    This function is read-only with respect to the input: it returns a new
    DataFrame and does not mutate the original. Missing values are not filled
    or imputed; the caller decides how to handle them.

    Operations performed:
        1. Validate that the input is a non-empty pandas DataFrame.
        2. Ensure the index is datetime-like (converts if possible).
        3. Remove duplicate dates, keeping the first occurrence per date.
        4. Sort the index in ascending chronological order.

    Args:
        df: The DataFrame to clean. Must have a datetime-convertible index.

    Returns:
        pd.DataFrame: A cleaned copy of the input with no duplicate dates,
                      sorted chronologically.

    Raises:
        TypeError: If the input is not a pandas DataFrame.
        ValueError: If the DataFrame is empty or its index cannot be converted
                    to datetime.
    """
    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("DataFrame is empty. Nothing to clean.")

    # ------------------------------------------------------------------
    # Work on a copy to avoid mutating the caller's DataFrame
    # ------------------------------------------------------------------
    cleaned = df.copy()

    # ------------------------------------------------------------------
    # Ensure the index is datetime-like
    # ------------------------------------------------------------------
    if not isinstance(cleaned.index, pd.DatetimeIndex):
        try:
            cleaned.index = pd.to_datetime(cleaned.index)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "DataFrame index must be convertible to datetime."
            ) from exc

    # ------------------------------------------------------------------
    # Remove duplicate dates (keep first occurrence per date)
    # ------------------------------------------------------------------
    cleaned = cleaned[~cleaned.index.duplicated(keep="first")]

    # ------------------------------------------------------------------
    # Sort chronologically (ascending by index)
    # ------------------------------------------------------------------
    cleaned = cleaned.sort_index()

    return cleaned


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    shuffle: bool = False,
) -> tuple:
    """
    Split time-series data into training and testing DataFrames.

    When shuffle=False (the default), the data is sorted chronologically and
    split so that all training observations precede all testing observations.
    This preserves the temporal ordering required for time-series forecasting.

    When shuffle=True, the data is randomly shuffled before splitting, which
    is generally not appropriate for time-series data but is available for
    non-time-series use cases.

    Args:
        df: The DataFrame to split.
        test_size: Proportion of the data to include in the test split.
            Must be between 0 and 1 (exclusive). Defaults to 0.2.
        shuffle: Whether to shuffle the data before splitting.
            Defaults to False for time-series safety.

    Returns:
        tuple: (train_df, test_df) - two pandas DataFrames that together
               contain all observations from the input without overlap.

    Raises:
        TypeError: If the input is not a pandas DataFrame.
        ValueError: If the DataFrame is empty or test_size is not in (0, 1).
    """
    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("DataFrame is empty. Nothing to split.")

    if not (0 < test_size < 1):
        raise ValueError("test_size must be between 0 and 1 (exclusive).")

    # ------------------------------------------------------------------
    # Work on a copy to avoid mutating the caller's DataFrame
    # ------------------------------------------------------------------
    data = df.copy()

    # ------------------------------------------------------------------
    # Order the data according to the shuffle flag
    # ------------------------------------------------------------------
    if shuffle:
        data = data.sample(frac=1, random_state=42)
    else:
        # Ensure chronological order for time-series safety
        data = data.sort_index()

    # ------------------------------------------------------------------
    # Compute split point and partition without overlap
    # ------------------------------------------------------------------
    n = len(data)
    n_test = max(1, int(n * test_size))

    train = data.iloc[:-n_test]
    test = data.iloc[-n_test:]

    return train, test