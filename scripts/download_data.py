"""
Execution script for downloading RELIANCE.NS historical stock data.

This script:
    1. Downloads historical data using src/data_collection.py.
    2. Validates the downloaded dataset.
    3. Saves the raw CSV if validation passes.
    4. Prints a summary of the dataset.

Usage:
    python scripts/download_data.py
"""

import sys
from pathlib import Path

# Add project root to Python path so we can import from src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_collection import download_stock_data, validate_stock_data, save_stock_data


def print_dataset_summary(data) -> None:
    """
    Print a human-readable summary of the downloaded dataset.

    Displays the number of records, first/last five rows, column names,
    date range, missing-value summary, and duplicate-date count.

    Args:
        data: The DataFrame containing the stock data.
    """
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"\nNumber of records: {len(data)}")

    print("\nFirst five rows:")
    print(data.head())

    print("\nLast five rows:")
    print(data.tail())

    print("\nColumn names:")
    print(list(data.columns))

    print(f"\nDate range: {data.index.min()} to {data.index.max()}")

    print("\nMissing-value summary:")
    missing = data.isna().sum()
    if (missing > 0).any():
        print(missing[missing > 0])
    else:
        print("No missing values found.")

    duplicate_count = int(data.index.duplicated().sum())
    print(f"\nDuplicate-date count: {duplicate_count}")

    print("=" * 60 + "\n")


def main() -> None:
    """
    Main execution function for the data download script.

    Downloads historical data, validates it, saves it to CSV if valid,
    and prints a summary of the dataset.
    """
    try:
        # Step 1: Download historical data
        print(f"Downloading historical data for RELIANCE.NS...")
        data = download_stock_data()

        # Step 2: Validate the dataset
        print("Validating the downloaded dataset...")
        is_valid, issues = validate_stock_data(data)

        if not is_valid:
            print("\n" + "=" * 60)
            print("VALIDATION FAILED")
            print("=" * 60)
            for issue in issues:
                print(f"  - {issue}")
            print(
                "\nPlease resolve the issues above before saving the data. "
                "No data has been modified or saved."
            )
            print("=" * 60 + "\n")
            sys.exit(1)

        # Step 3: Save the raw CSV if validation passes
        save_stock_data(data)

        # Step 4: Print dataset summary
        print_dataset_summary(data)

    except Exception as exc:
        print(f"\nError: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()