"""
StockSense - AI-Based Stock Price Prediction System

Core source package containing all pipeline modules:
- data_collection: Downloads historical stock data from yfinance
- preprocessing: Cleans and prepares raw data
- feature_engineering: Creates technical indicators and target variables
- model_training: Trains XGBoost regression models
- evaluation: Computes metrics and backtesting results
- prediction: Generates next-day closing price forecasts
- utils: Shared utilities, paths, logging, and config helpers
"""

__version__ = "1.0.0"
__author__ = "StockSense Team"