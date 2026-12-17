"""
Sidebar Component
=================

Renders the navigation sidebar for the StockSense Streamlit app.
"""

import streamlit as st


def render_sidebar() -> str:
    """
    Render the sidebar navigation and return the selected page name.

    Returns:
        Selected page name as a string.
    """
    st.sidebar.title("📈 StockSense")
    st.sidebar.markdown("**RELIANCE.NS Price Prediction**")

    page = st.sidebar.radio(
        "Navigate to",
        ["Home", "Exploratory Data Analysis", "Next-Day Prediction", "Model Performance"],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Pipeline Status")
    st.sidebar.write("Model: Not trained")
    st.sidebar.write("Data: Not loaded")

    return page