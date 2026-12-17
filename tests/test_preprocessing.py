"""
Unit tests for the preprocessing module.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_data, split_train_test


class TestCleanData:
    """Tests for the clean_data function."""

    def test_clean_data_removes_duplicates(self):
        """Duplicate dates should be removed, keeping first occurrence."""
        df = pd.DataFrame(
            {"Close": [100, 101, 102]},
            index=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
        )
        cleaned = clean_data(df)
        assert len(cleaned) == 2  # duplicate date removed
        assert not cleaned.index.duplicated().any()

    def test_clean_data_is_sorted(self):
        """Cleaned data should be sorted by date."""
        df = pd.DataFrame(
            {"Close": [100, 102, 101]},
            index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
        )
        cleaned = clean_data(df)
        assert cleaned.index.is_monotonic_increasing

    def test_clean_data_preserves_original(self):
        """Original DataFrame should not be mutated by clean_data."""
        df = pd.DataFrame(
            {"Close": [100, 101, 102]},
            index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
        )
        original = df.copy()
        clean_data(df)
        pd.testing.assert_frame_equal(df, original)

    def test_clean_data_invalid_input_type(self):
        """Should raise TypeError for non-DataFrame input."""
        with pytest.raises(TypeError):
            clean_data([1, 2, 3])  # type: ignore[arg-type]

    def test_clean_data_empty_dataframe(self):
        """Should raise ValueError for empty DataFrame."""
        with pytest.raises(ValueError):
            clean_data(pd.DataFrame())

    def test_clean_data_does_not_fill_missing_values(self):
        """Missing values should not be imputed by clean_data."""
        df = pd.DataFrame(
            {"Close": [100.0, np.nan, 102.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        )
        cleaned = clean_data(df)
        assert cleaned["Close"].isna().sum() == 1

    def test_clean_data_converts_string_index_to_datetime(self):
        """String date index should be converted to datetime."""
        df = pd.DataFrame(
            {"Close": [100, 101]},
            index=["2024-01-02", "2024-01-01"],
        )
        cleaned = clean_data(df)
        assert isinstance(cleaned.index, pd.DatetimeIndex)
        assert cleaned.index.is_monotonic_increasing


class TestSplitTrainTest:
    """Tests for the split_train_test function."""

    def test_split_produces_two_sets(self):
        """Split should return exactly two DataFrames."""
        df = pd.DataFrame(
            {"Close": range(100)},
            index=pd.date_range("2024-01-01", periods=100, freq="D"),
        )
        train, test = split_train_test(df, test_size=0.2, shuffle=False)
        assert len(train) + len(test) == len(df)
        assert len(test) == 20

    def test_split_preserves_time_order(self):
        """When shuffle=False, all train dates should precede test dates."""
        df = pd.DataFrame(
            {"Close": range(100)},
            index=pd.date_range("2024-01-01", periods=100, freq="D"),
        )
        train, test = split_train_test(df, test_size=0.2, shuffle=False)
        assert train.index.max() <= test.index.min()

    def test_split_no_overlap(self):
        """Train and test sets should not share any index values."""
        df = pd.DataFrame(
            {"Close": range(50)},
            index=pd.date_range("2024-01-01", periods=50, freq="D"),
        )
        train, test = split_train_test(df, test_size=0.2, shuffle=False)
        assert len(set(train.index) & set(test.index)) == 0

    def test_split_invalid_test_size_zero(self):
        """test_size=0 should raise ValueError."""
        df = pd.DataFrame(
            {"Close": range(10)},
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )
        with pytest.raises(ValueError):
            split_train_test(df, test_size=0, shuffle=False)

    def test_split_invalid_test_size_one(self):
        """test_size=1 should raise ValueError."""
        df = pd.DataFrame(
            {"Close": range(10)},
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )
        with pytest.raises(ValueError):
            split_train_test(df, test_size=1, shuffle=False)

    def test_split_invalid_test_size_negative(self):
        """Negative test_size should raise ValueError."""
        df = pd.DataFrame(
            {"Close": range(10)},
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )
        with pytest.raises(ValueError):
            split_train_test(df, test_size=-0.1, shuffle=False)

    def test_split_invalid_test_size_gt_one(self):
        """test_size > 1 should raise ValueError."""
        df = pd.DataFrame(
            {"Close": range(10)},
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )
        with pytest.raises(ValueError):
            split_train_test(df, test_size=1.5, shuffle=False)

    def test_split_invalid_input_type(self):
        """Should raise TypeError for non-DataFrame input."""
        with pytest.raises(TypeError):
            split_train_test([1, 2, 3], shuffle=False)  # type: ignore[arg-type]

    def test_split_empty_dataframe(self):
        """Should raise ValueError for empty DataFrame."""
        with pytest.raises(ValueError):
            split_train_test(pd.DataFrame(), shuffle=False)

    def test_split_with_shuffle(self):
        """When shuffle=True, data should be shuffled before split."""
        df = pd.DataFrame(
            {"Close": range(100)},
            index=pd.date_range("2024-01-01", periods=100, freq="D"),
        )
        train, test = split_train_test(df, test_size=0.2, shuffle=True)
        assert len(train) + len(test) == len(df)
        assert len(test) == 20