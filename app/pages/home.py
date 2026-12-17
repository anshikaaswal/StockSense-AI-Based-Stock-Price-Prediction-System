"""
Home Page
=========

Landing page for the StockSense Streamlit application.
"""

import streamlit as st


def render_home() -> None:
    """Render the home page content."""
    st.header("Welcome to StockSense")
    st.write(
        """
        StockSense is an AI-based stock price prediction system designed to forecast
        the next trading day's closing price for **RELIANCE.NS** (Reliance Industries
        Limited, NSE) using historical market data and machine learning.

        ### Features
        - 📊 Historical data collection from Yahoo Finance
        - 🔧 Technical indicator feature engineering (SMA, EMA, RSI, MACD, Bollinger Bands)
        - 🤖 XGBoost regression model for price prediction
        - 📈 Interactive visualizations with Plotly
        - 🖥️ Streamlit dashboard for exploration and predictions

        ### How to Use
        1. Use the sidebar to navigate between pages
        2. Explore the data on the EDA page
        3. View next-day price predictions on the Prediction page
        4. Review model performance on the Model Performance page

        ### Getting Started
        Run the training pipeline:
        ```bash
        python scripts/run_pipeline.py
        ```

        Launch the Streamlit app:
        ```bash
        streamlit run app/main.py
        ```
        """
    )