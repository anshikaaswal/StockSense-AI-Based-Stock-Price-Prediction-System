"""
Unit tests for the model_training module.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_training import train_xgboost


class TestTrainXGBoost:
    """Tests for the train_xgboost function."""

    def test_train_returns_model_and_metrics(self):
        """Training should return an XGBRegressor and a metrics dict."""
        X_train = pd.DataFrame(np.random.randn(50, 3), columns=["f1", "f2", "f3"])
        y_train = pd.Series(np.random.randn(50) * 10 + 100)
        X_test = pd.DataFrame(np.random.randn(20, 3), columns=["f1", "f2", "f3"])
        y_test = pd.Series(np.random.randn(20) * 10 + 100)

        model, metrics = train_xgboost(X_train, y_train, X_test, y_test)

        from xgboost import XGBRegressor
        assert isinstance(model, XGBRegressor)
        assert "test_rmse" in metrics
        assert "test_r2" in metrics
        assert "train_mae" in metrics