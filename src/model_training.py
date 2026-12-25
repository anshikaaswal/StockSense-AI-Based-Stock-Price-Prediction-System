"""
Model Training Module
=====================

Responsible for training regression models on engineered features,
performing hyperparameter tuning, and serializing trained models with joblib.

Models supported:
    - Baseline (naive: tomorrow's close = today's close)
    - Linear Regression
    - Random Forest Regressor
    - XGBoost Regressor

Output:
    models/trained/*.pkl - Serialized models
    models/metadata/*.json - Training metrics and hyperparameters
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from xgboost import XGBRegressor

from src.utils import (
    setup_logging,
    ensure_dir,
    TRAINED_MODELS_DIR,
    MODEL_METADATA_DIR,
    PROJECT_ROOT,
)

logger = setup_logging(__name__)

# Model registry: maps model name to training function and file suffix
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {}


def train_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    close_prices_train: Optional[pd.Series] = None,
    close_prices_test: Optional[pd.Series] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Train a naive baseline model: tomorrow's closing price = today's closing price.

    This baseline provides a reference point to judge whether machine learning
    models actually improve prediction performance. If an ML model cannot beat
    the naive baseline, it has no predictive value.

    The baseline does not "learn" parameters. It simply uses today's Close price
    as the prediction for tomorrow's Close price.

    Args:
        X_train: Training feature matrix (not used for prediction, kept for API
                 consistency).
        y_train: Training target vector (used only for metrics).
        X_test: Test feature matrix (not used for prediction, kept for API
                consistency).
        y_test: Test target vector (used only for metrics).
        close_prices_train: Actual Close prices aligned with X_train index.
                            Required for baseline predictions on train set.
        close_prices_test: Actual Close prices aligned with X_test index.
                           Required for baseline predictions on test set.

    Returns:
        Tuple of (model_info dict, metrics dict). The model_info dict contains
        the baseline rule description rather than a fitted estimator object.
    """
    if close_prices_train is None:
        close_prices_train = pd.Series(index=y_train.index, dtype=float)
        logger.warning("No close_prices_train provided; baseline train predictions unavailable.")
    if close_prices_test is None:
        close_prices_test = pd.Series(index=y_test.index, dtype=float)
        logger.warning("No close_prices_test provided; baseline test predictions unavailable.")

    train_pred = close_prices_train.reindex(y_train.index) if not close_prices_train.empty else y_train
    test_pred = close_prices_test.reindex(y_test.index) if not close_prices_test.empty else y_test

    train_pred_arr = np.asarray(train_pred, dtype=float)
    test_pred_arr = np.asarray(test_pred, dtype=float)
    y_train_arr = np.asarray(y_train, dtype=float)
    y_test_arr = np.asarray(y_test, dtype=float)

    metrics = {
        "train_mae": float(mean_absolute_error(y_train_arr, train_pred_arr)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train_arr, train_pred_arr))),
        "train_r2": float(r2_score(y_train_arr, train_pred_arr)),
        "test_mae": float(mean_absolute_error(y_test_arr, test_pred_arr)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test_arr, test_pred_arr))),
        "test_r2": float(r2_score(y_test_arr, test_pred_arr)),
        "hyperparameters": {"rule": "tomorrow_close = today_close"},
    }

    model_info = {
        "model_type": "baseline",
        "rule": "Close[t+1] ≈ Close[t]",
        "description": "Naive baseline: predict tomorrow's closing price as today's closing price.",
    }

    logger.info(
        f"Baseline: Test RMSE={metrics['test_rmse']:.4f}, Test R²={metrics['test_r2']:.4f}"
    )
    return model_info, metrics


def train_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Tuple[LinearRegression, Dict[str, Any]]:
    """
    Train a Linear Regression model.

    Linear Regression models the relationship between input features and the
    target as a linear combination:

        y = w_1*x_1 + w_2*x_2 + ... + w_n*x_n + b

    where w_i are coefficients (learned during .fit()) and b is the intercept.

    How .fit() works:
        - Uses Ordinary Least Squares (OLS) to minimize the sum of squared
          residuals between predicted and actual target values.
        - Solves the normal equation: w = (X^T X)^{-1} X^T y (or uses an
          iterative solver for large datasets).
        - Learns one coefficient per feature plus one intercept.

    How .predict() works:
        - Computes X @ w + b for each row in X.
        - Returns the predicted target values.

    Strengths:
        - Simple, interpretable, fast to train.
        - Coefficients show direction and magnitude of feature influence.
        - Works well when relationships are approximately linear.

    Limitations:
        - Cannot capture non-linear patterns.
        - Sensitive to outliers.
        - Assumes features are not highly collinear (multicollinearity).
        - Stock prices often exhibit non-linear, noisy patterns.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        hyperparameters: Optional dict (LinearRegression has few hyperparams;
                         accepts 'fit_intercept').

    Returns:
        Tuple of (trained LinearRegression model, metrics dict).
    """
    params = hyperparameters if hyperparameters else {}
    fit_intercept = params.get("fit_intercept", True)

    model = LinearRegression(fit_intercept=fit_intercept)

    logger.info("Training Linear Regression...")
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    metrics = {
        "train_mae": float(mean_absolute_error(y_train, train_pred)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "train_r2": float(r2_score(y_train, train_pred)),
        "test_mae": float(mean_absolute_error(y_test, test_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "test_r2": float(r2_score(y_test, test_pred)),
        "hyperparameters": {
            "fit_intercept": fit_intercept,
            "n_features": X_train.shape[1],
            "coefficients": model.coef_.tolist(),
            "intercept": float(model.intercept_),
        },
    }

    logger.info(
        f"Linear Regression: Test RMSE={metrics['test_rmse']:.4f}, "
        f"Test R²={metrics['test_r2']:.4f}"
    )
    return model, metrics


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Tuple[RandomForestRegressor, Dict[str, Any]]:
    """
    Train a Random Forest Regressor.

    A Random Forest is an ensemble of decision trees. Each tree is trained on
    a bootstrap sample (random subset with replacement) of the training data,
    and at each split only a random subset of features is considered.

    How .fit() works:
        - Builds n_estimators decision trees.
        - For each tree: draw a bootstrap sample of rows, then recursively split
          nodes using the feature/threshold that best reduces variance.
        - At each split, only max_features randomly chosen features are
          considered (decorrelates trees).
        - Each tree grows until stopping criteria (max_depth, min_samples_leaf,
          etc.) are met.

    How .predict() works:
        - Each tree produces a prediction for the input.
        - Final prediction is the average of all tree predictions (regression).

    Strengths:
        - Captures non-linear relationships and interactions.
        - Robust to outliers (ensemble averaging).
        - Provides feature importance scores.
        - Less prone to overfitting than a single decision tree.

    Limitations:
        - Can still overfit with too many trees or too deep trees.
        - Less interpretable than linear models.
        - Extrapolates poorly (predictions bounded by training data range).

    Important hyperparameters:
        - n_estimators: Number of trees in the forest.
        - max_depth: Maximum depth of each tree.
        - min_samples_split: Minimum samples required to split a node.
        - min_samples_leaf: Minimum samples required at a leaf node.
        - max_features: Number of features to consider at each split.
        - bootstrap: Whether bootstrap sampling is used.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        hyperparameters: Optional dict of RandomForestRegressor parameters.

    Returns:
        Tuple of (trained RandomForestRegressor model, metrics dict).
    """
    default_params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "random_state": 42,
        "n_jobs": -1,
    }
    params = {**default_params, **(hyperparameters or {})}

    model = RandomForestRegressor(**params)

    logger.info("Training Random Forest Regressor...")
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    metrics = {
        "train_mae": float(mean_absolute_error(y_train, train_pred)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "train_r2": float(r2_score(y_train, train_pred)),
        "test_mae": float(mean_absolute_error(y_test, test_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "test_r2": float(r2_score(y_test, test_pred)),
        "hyperparameters": params,
    }

    logger.info(
        f"Random Forest: Test RMSE={metrics['test_rmse']:.4f}, "
        f"Test R²={metrics['test_r2']:.4f}"
    )
    return model, metrics


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    hyperparameters: Optional[Dict[str, Any]] = None,
    tune_hyperparameters: bool = False,
    model_name: str = "xgboost_reliance.pkl",
) -> Tuple[XGBRegressor, Dict[str, Any]]:
    """
    Train an XGBoost regressor on the provided data.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        hyperparameters: Optional dict of XGBoost hyperparameters.
        tune_hyperparameters: Whether to run GridSearchCV for tuning.
        model_name: Filename for the serialized model.

    Returns:
        Tuple of (trained model, metrics dictionary).
    """
    # Default hyperparameters
    default_params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
    }

    params = hyperparameters if hyperparameters else default_params

    if tune_hyperparameters:
        logger.info("Starting hyperparameter tuning with TimeSeriesSplit...")
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
        }
        tscv = TimeSeriesSplit(n_splits=3)
        grid = GridSearchCV(
            XGBRegressor(random_state=42, n_jobs=-1),
            param_grid,
            cv=tscv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        params = grid.best_params_
        logger.info(f"Best hyperparameters: {params}")

    # Train final model
    logger.info("Training XGBoost regressor...")
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)

    # Evaluate on train and test
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    metrics = {
        "train_mae": float(mean_absolute_error(y_train, train_pred)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "train_r2": float(r2_score(y_train, train_pred)),
        "test_mae": float(mean_absolute_error(y_test, test_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "test_r2": float(r2_score(y_test, test_pred)),
        "hyperparameters": params,
    }

    logger.info(f"Test RMSE: {metrics['test_rmse']:.4f}, Test R²: {metrics['test_r2']:.4f}")

    return model, metrics


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    close_prices_train: Optional[pd.Series] = None,
    close_prices_test: Optional[pd.Series] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Train all models (baseline, Linear Regression, Random Forest, XGBoost).

    Orchestrates training of every model using X_train/y_train only, then
    evaluates on X_test/y_test. Results are returned as a dictionary keyed
    by model name.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        close_prices_train: Actual Close prices aligned with X_train index
                            (needed for baseline).
        close_prices_test: Actual Close prices aligned with X_test index
                           (needed for baseline).
        config: Configuration dictionary. If provided, reads model hyperparameters
                from config['model']['hyperparameters'].

    Returns:
        Dictionary mapping model name to {'model': model_object, 'metrics': metrics_dict}.
        For baseline, 'model' is a model_info dict instead of an estimator.
    """
    if config is None:
        config = {}

    model_config = config.get("model", {})
    hyperparameters = model_config.get("hyperparameters", {})
    tune_hyperparameters = model_config.get("tune_hyperparameters", False)

    results: Dict[str, Dict[str, Any]] = {}

    # --- Baseline ---
    logger.info("\n" + "=" * 60)
    logger.info("Training Baseline Model")
    logger.info("=" * 60)
    baseline_model, baseline_metrics = train_baseline(
        X_train, y_train, X_test, y_test,
        close_prices_train=close_prices_train,
        close_prices_test=close_prices_test,
    )
    results["baseline"] = {
        "model": baseline_model,
        "metrics": baseline_metrics,
    }

    # --- Linear Regression ---
    logger.info("\n" + "=" * 60)
    logger.info("Training Linear Regression")
    logger.info("=" * 60)
    lr_model, lr_metrics = train_linear_regression(
        X_train, y_train, X_test, y_test,
        hyperparameters=hyperparameters.get("linear_regression", {}),
    )
    results["linear_regression"] = {
        "model": lr_model,
        "metrics": lr_metrics,
    }

    # --- Random Forest ---
    logger.info("\n" + "=" * 60)
    logger.info("Training Random Forest Regressor")
    logger.info("=" * 60)
    rf_model, rf_metrics = train_random_forest(
        X_train, y_train, X_test, y_test,
        hyperparameters=hyperparameters.get("random_forest", {}),
    )
    results["random_forest"] = {
        "model": rf_model,
        "metrics": rf_metrics,
    }

    # --- XGBoost ---
    logger.info("\n" + "=" * 60)
    logger.info("Training XGBoost Regressor")
    logger.info("=" * 60)
    xgb_model, xgb_metrics = train_xgboost(
        X_train, y_train, X_test, y_test,
        hyperparameters=hyperparameters.get("xgboost", hyperparameters),
        tune_hyperparameters=tune_hyperparameters,
    )
    results["xgboost"] = {
        "model": xgb_model,
        "metrics": xgb_metrics,
    }

    logger.info("\n" + "=" * 60)
    logger.info("All models trained successfully")
    logger.info("=" * 60)
    for name, result in results.items():
        m = result["metrics"]
        logger.info(
            f"  {name:20s} - Test RMSE: {m['test_rmse']:.4f}, "
            f"Test R²: {m['test_r2']:.4f}"
        )

    return results


def save_model(
    model: Any,
    metrics: Dict[str, Any],
    model_name: str = "model.pkl",
    metadata_name: str = "metadata.json",
) -> Tuple[Path, Path]:
    """
    Serialize the trained model and save training metadata.

    Works with any model type (baseline info dict, LinearRegression,
    RandomForestRegressor, XGBRegressor).

    Args:
        model: Trained model object or model info dictionary.
        metrics: Dictionary of training/test metrics.
        model_name: Filename for the .pkl model file.
        metadata_name: Filename for the metadata JSON file.

    Returns:
        Tuple of (model_path, metadata_path).
    """
    ensure_dir(TRAINED_MODELS_DIR)
    ensure_dir(MODEL_METADATA_DIR)

    model_path = TRAINED_MODELS_DIR / model_name
    metadata_path = MODEL_METADATA_DIR / metadata_name

    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metadata saved to {metadata_path}")

    return model_path, metadata_path


def load_model(model_name: str = "model.pkl") -> Any:
    """
    Load a serialized model from disk.

    Args:
        model_name: Filename of the .pkl model file.

    Returns:
        Loaded model object (any type).
    """
    model_path = TRAINED_MODELS_DIR / model_name

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")
    return model