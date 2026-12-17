"""
StockSense Streamlit Application
================================

Entry point for the Streamlit dashboard.
Run with: streamlit run app/main.py
"""

import streamlit as st

from app.components.sidebar import render_sidebar
from app.pages.home import render_home
from app.pages.eda import render_eda
from app.pages.prediction import render_prediction
from app.pages.model_performance import render_model_performance


def main() -> None:
    """Configure the Streamlit page and render the multi-page app."""
    st.set_page_config(
        page_title="StockSense - RELIANCE.NS Price Prediction",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("📈 StockSense - AI-Based Stock Price Prediction")
    st.markdown("**Predicting the next trading day's closing price for RELIANCE.NS (NSE)**")

    # Sidebar navigation
    page = render_sidebar()

    # Route to the selected page
    if page == "Home":
        render_home()
    elif page == "Exploratory Data Analysis":
        render_eda()
    elif page == "Next-Day Prediction":
        render_prediction()
    elif page == "Model Performance":
        render_model_performance()


if __name__ == "__main__":
    main()