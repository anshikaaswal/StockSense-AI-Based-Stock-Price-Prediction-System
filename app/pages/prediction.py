"""
Next-Day Prediction Page
========================

Displays the predicted next trading day's closing price for RELIANCE.NS.
"""

import streamlit as st


def render_prediction() -> None:
    """Render the prediction page content."""
    st.header("Next-Day Price Prediction")

    if st.button("Run Prediction"):
        with st.spinner("Loading model and preparing data..."):
            st.info("Prediction functionality requires a trained model. Run the pipeline first.")
            # Future: call src.prediction.predict_next_day()

    st.subheader("Predicted Closing Price")
    st.metric(label="RELIANCE.NS Next Day Close", value="-- INR", delta="--")