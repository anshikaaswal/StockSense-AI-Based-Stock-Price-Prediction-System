"""
End-to-End Pipeline Runner
==========================

Executes the full StockSense pipeline:
    1. Data Collection (yfinance download)
    2. Preprocessing (cleaning, train/test split)
    3. Feature Engineering (technical indicators, target variable)
    4. Model Training (XGBoost)
    5. Evaluation (metrics + visualizations)

Usage:
    python scripts/run_pipeline.py
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_collection import download_stock_data
from src.preprocessing import clean_data, split_train_test, save_processed_data
from src.feature_engineering import (
    add_technical_indicators,
    add_lag_features,
    add_rolling_features,
    create_target_variable,
    prepare_features_target,
    save_feature_data,
)
from src.model_training import train_xgboost, save_model
from src.evaluation import evaluate_model
from src.utils import setup_logging

logger = setup_logging(__name__)


def run_pipeline(
    ticker: str = "RELIANCE.NS",
    start_date: str = "2018-01-01",
    end_date: str | None = None,
    tune_hyperparameters: bool = False,
) -> None:
    """
    Run the complete StockSense training pipeline.

    Args:
        ticker: Stock ticker symbol.
        start_date: Start date for data download.
        end_date: End date for data download.
        tune_hyperparameters: Whether to run XGBoost hyperparameter tuning.
    """
    logger.info("=" * 60)
    logger.info("Starting StockSense End-to-End Pipeline")
    logger.info("=" * 60)

    # Step 1: Data Collection
    logger.info("\n[Step 1/5] Data Collection")
    df_raw = download_stock_data(ticker=ticker, start_date=start_date, end_date=end_date)

    # Step 2: Preprocessing
    logger.info("\n[Step 2/5] Preprocessing")
    df_clean = clean_data(df_raw)
    train_df, test_df = split_train_test(df_clean, test_size=0.2, shuffle=False)
    save_processed_data(train_df, filename="train.csv")
    save_processed_data(test_df, filename="test.csv")

    # Step 3: Feature Engineering
    logger.info("\n[Step 3/5] Feature Engineering")
    train_df = add_technical_indicators(train_df)
    train_df = add_lag_features(train_df)
    train_df = add_rolling_features(train_df)
    train_df = create_target_variable(train_df)

    test_df = add_technical_indicators(test_df)
    test_df = add_lag_features(test_df)
    test_df = add_rolling_features(test_df)
    test_df = create_target_variable(test_df)

    X_train, y_train = prepare_features_target(train_df)
    X_test, y_test = prepare_features_target(test_df)
    save_feature_data(X_train, y_train, feature_filename="X_train.csv", target_filename="y_train.csv")
    save_feature_data(X_test, y_test, feature_filename="X_test.csv", target_filename="y_test.csv")

    # Step 4: Model Training
    logger.info("\n[Step 4/5] Model Training")
    model, metrics = train_xgboost(
        X_train, y_train, X_test, y_test,
        tune_hyperparameters=tune_hyperparameters,
    )
    save_model(model, metrics)

    # Step 5: Evaluation
    logger.info("\n[Step 5/5] Evaluation")
    test_pred = model.predict(X_test)
    evaluate_model(y_test.values, test_pred, dates=X_test.index, save_plots=True)

    logger.info("\n" + "=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_pipeline()