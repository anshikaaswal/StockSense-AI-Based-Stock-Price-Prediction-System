"""
Unit tests for the feature_engineering module.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_engineering import (
    add_lag_features,
    add_rolling_features,
    add_technical_indicators,
    create_target_variable,
    prepare_features_target,
)


class TestAddTechnicalIndicators:
    """Tests for the add_technical_indicators function."""

    def test_adds_expected_columns(self):
        """Technical indicators should add SMA, EMA, RSI, MACD, Bollinger columns."""
        df = pd.DataFrame(
            {"Close": np.random.randn(100).cumsum() + 100},
            index=pd.date_range("2024-01-01", periods=100, freq="D"),
        )
        result = add_technical_indicators(df)
        expected_cols = ["SMA_5", "SMA_10", "SMA_20", "SMA_50", "EMA_12", "EMA_26", "RSI_14", "MACD", "MACD_Signal", "BB_Upper", "BB_Lower", "Volatility"]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"


class TestAddLagFeatures:
    """Tests for the add_lag_features function."""

    def test_adds_lag_columns(self):
        """Lag features should create shifted Close columns."""
        df = pd.DataFrame(
            {"Close": range(10)},
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )
        result = add_lag_features(df, lags=[1, 2])
        assert "Close_Lag_1" in result.columns
        assert "Close_Lag_2" in result.columns
        assert result["Close_Lag_1"].iloc[2] == 1  # Close at index 1


class TestCreateTargetVariable:
    """Tests for the create_target_variable function."""

    def test_creates_target_column(self):
        """Target column should be created with shifted Close values."""
        df = pd.DataFrame(
            {"Close": range(10)},
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )
        result = create_target_variable(df, shift=1)
        assert "Target" in result.columns
        assert result["Target"].iloc[0] == 1  # Next day's close
        assert pd.isna(result["Target"].iloc[-1])  # Last row has no next day


class TestPrepareFeaturesTarget:
    """Tests for the prepare_features_target function."""

    def test_returns_X_and_y(self):
        """Should return feature matrix X and target vector y."""
        df = pd.DataFrame(
            {"Close": range(20), "Feature1": range(20, 40), "Target": range(100, 120)},
            index=pd.date_range("2024-01-01", periods=20, freq="D"),
        )
        X, y = prepare_features_target(df, feature_columns=["Feature1"], target_column="Target")
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)