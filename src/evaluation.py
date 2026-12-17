"""
Evaluation Module
=================

Responsible for computing regression metrics, performing backtesting,
and generating evaluation visualizations with Plotly.

Output:
    visualizations/evaluation/ - Prediction vs Actual plots, residual plots
    Console/log output of MAE, RMSE, MAPE, R² metrics
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils import setup_logging, ensure_dir, EVALUATION_DIR, PROJECT_ROOT

logger = setup_logging(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute standard regression metrics.

    Args:
        y_true: Ground truth target values.
        y_pred: Predicted target values.

    Returns:
        Dictionary with MAE, RMSE, MAPE, R².
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    r2 = float(r2_score(y_true, y_pred))

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2,
    }

    logger.info(
        f"Evaluation Metrics - MAE: {mae:.4f}, RMSE: {rmse:.4f}, "
        f"MAPE: {mape:.2f}%, R²: {r2:.4f}"
    )

    return metrics


def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: Optional[pd.DatetimeIndex] = None,
    save_path: Optional[Path] = None,
) -> go.Figure:
    """
    Create an interactive Plotly chart comparing predicted vs actual close prices.

    Args:
        y_true: Actual close prices.
        y_pred: Predicted close prices.
        dates: Optional DatetimeIndex for the x-axis.
        save_path: Optional path to save the HTML file.

    Returns:
        Plotly Figure object.
    """
    x = dates if dates is not None else np.arange(len(y_true))

    fig = make_subplots(rows=1, col=1, subplot_titles=["Predicted vs Actual Closing Price"])

    fig.add_trace(
        go.Scatter(x=x, y=y_true, mode="lines", name="Actual", line=dict(color="#1f77b4"))
    )
    fig.add_trace(
        go.Scatter(x=x, y=y_pred, mode="lines", name="Predicted", line=dict(color="#ff7f0e"))
    )

    fig.update_layout(
        title="RELIANCE.NS - Predicted vs Actual Closing Price",
        xaxis_title="Date",
        yaxis_title="Price (INR)",
        hovermode="x unified",
        template="plotly_white",
        width=1000,
        height=600,
    )

    if save_path:
        ensure_dir(save_path.parent)
        fig.write_html(str(save_path))
        logger.info(f"Prediction vs Actual plot saved to {save_path}")

    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[Path] = None,
) -> go.Figure:
    """
    Create a residual plot to analyze prediction errors.

    Args:
        y_true: Actual close prices.
        y_pred: Predicted close prices.
        save_path: Optional path to save the HTML file.

    Returns:
        Plotly Figure object.
    """
    residuals = y_true - y_pred

    fig = make_subplots(rows=1, col=1, subplot_titles=["Residual Analysis"])

    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color="#2ca02c", size=8, opacity=0.6),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red")

    fig.update_layout(
        title="Residual Plot - Predicted vs Residuals",
        xaxis_title="Predicted Price (INR)",
        yaxis_title="Residual (Actual - Predicted)",
        template="plotly_white",
        width=1000,
        height=600,
    )

    if save_path:
        ensure_dir(save_path.parent)
        fig.write_html(str(save_path))
        logger.info(f"Residual plot saved to {save_path}")

    return fig


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: Optional[pd.DatetimeIndex] = None,
    save_plots: bool = True,
) -> Dict[str, float]:
    """
    Run full evaluation: compute metrics and optionally save plots.

    Args:
        y_true: Actual close prices.
        y_pred: Predicted close prices.
        dates: Optional DatetimeIndex for plot x-axis.
        save_plots: Whether to save visualization HTML files.

    Returns:
        Dictionary of computed metrics.
    """
    metrics = compute_metrics(y_true, y_pred)

    if save_plots:
        ensure_dir(EVALUATION_DIR)
        plot_predictions_vs_actual(
            y_true,
            y_pred,
            dates=dates,
            save_path=EVALUATION_DIR / "prediction_vs_actual.html",
        )
        plot_residuals(
            y_true,
            y_pred,
            save_path=EVALUATION_DIR / "residuals.html",
        )

    return metrics