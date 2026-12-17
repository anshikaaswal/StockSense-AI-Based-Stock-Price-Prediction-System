"""
Model Training Module
=====================

Responsible for training the XGBoost regression model on engineered features,
performing hyperparameter tuning, and serializing the trained model with joblib.

Output:
    models/trained/xgboost_reliance.pkl - Serialized model
    models/metadata/training_metadata.json - Training metrics and hyperparameters
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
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


def save_model(
    model: XGBRegressor,
    metrics: Dict[str, Any],
    model_name: str = "xgboost_reliance.pkl",
    metadata_name: str = "training_metadata.json",
) -> Tuple[Path, Path]:
    """
    Serialize the trained model and save training metadata.

    Args:
        model: Trained XGBoostRegressor instance.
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


def load_model(model_name: str = "xgboost_reliance.pkl") -> XGBRegressor:
    """
    Load a serialized XGBoost model from disk.

    Args:
        model_name: Filename of the .pkl model file.

    Returns:
        Loaded XGBRegressor instance.
    """
    model_path = TRAINED_MODELS_DIR / model_name

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")
    return model