"""
Unit tests for the evaluation module.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import compute_metrics, evaluate_model


class TestComputeMetrics:
    """Tests for the compute_metrics function."""

    def test_returns_expected_keys(self):
        """Metrics dict should contain MAE, RMSE, MAPE, R2."""
        y_true = np.array([100, 102, 101, 103, 105])
        y_pred = np.array([99, 103, 100, 104, 106])

        metrics = compute_metrics(y_true, y_pred)
        assert "MAE" in metrics
        assert "RMSE" in metrics
        assert "MAPE" in metrics
        assert "R2" in metrics

    def test_perfect_prediction(self):
        """Perfect predictions should yield MAE=0, RMSE=0, R2=1."""
        y_true = np.array([100, 102, 101])
        y_pred = np.array([100, 102, 101])

        metrics = compute_metrics(y_true, y_pred)
        assert metrics["MAE"] == 0.0
        assert metrics["RMSE"] == 0.0
        assert metrics["R2"] == 1.0


class TestEvaluateModel:
    """Tests for the evaluate_model function."""

    def test_evaluate_returns_metrics(self):
        """evaluate_model should return a metrics dictionary."""
        y_true = np.array([100, 102, 101, 103, 105])
        y_pred = np.array([99, 103, 100, 104, 106])

        metrics = evaluate_model(y_true, y_pred, save_plots=False)
        assert isinstance(metrics, dict)
        assert "MAE" in metrics