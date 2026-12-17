"""
Unit tests for the data_collection module.
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_collection import download_stock_data
from src.preprocessing import load_raw_data


class TestDownloadStockData:
    """Tests for the download_stock_data function."""

    @patch("src.data_collection.yf.download")
    def test_download_returns_dataframe(self, mock_download):
        """Downloaded data should be a non-empty DataFrame with OHLCV columns."""
        mock_download.return_value = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "High": [102.0, 103.0],
                "Low": [99.0, 100.0],
                "Close": [101.0, 102.0],
                "Adj Close": [101.0, 102.0],
                "Volume": [1000, 1100],
            },
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )
        mock_download.return_value.index.name = "Date"

        df = download_stock_data(
            ticker="RELIANCE.NS", start_date="2024-01-01", end_date="2024-01-31"
        )
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "Close" in df.columns
        assert "Volume" in df.columns

    @patch("src.data_collection.yf.download")
    def test_download_has_date_index(self, mock_download):
        """DataFrame index should be named 'Date'."""
        mock_download.return_value = pd.DataFrame(
            {"Close": [100.0]},
            index=pd.to_datetime(["2024-01-01"]),
        )
        mock_download.return_value.index.name = "Date"

        df = download_stock_data(
            ticker="RELIANCE.NS", start_date="2024-01-01", end_date="2024-01-31"
        )
        assert df.index.name == "Date"

    @patch("src.data_collection.yf.download")
    def test_download_uses_defaults_when_no_args(self, mock_download):
        """Calling without arguments should use module-level defaults (RELIANCE.NS, 5y)."""
        mock_download.return_value = pd.DataFrame(
            {"Close": [100.0]},
            index=pd.to_datetime(["2024-01-01"]),
        )
        mock_download.return_value.index.name = "Date"

        df = download_stock_data()
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        # Verify yf.download was called with period (not start/end)
        _, kwargs = mock_download.call_args
        assert "period" in kwargs
        assert kwargs["period"] == "5y"


class TestLoadRawData:
    """Tests for the load_raw_data function."""

    def test_load_raw_data_raises_if_missing(self):
        """Loading raw data should raise FileNotFoundError if file does not exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Temporarily point RAW_DATA_DIR to empty temp dir
            import src.preprocessing as pp

            original_dir = pp.RAW_DATA_DIR
            pp.RAW_DATA_DIR = Path(tmpdir)
            try:
                with pytest.raises(FileNotFoundError):
                    load_raw_data()
            finally:
                pp.RAW_DATA_DIR = original_dir