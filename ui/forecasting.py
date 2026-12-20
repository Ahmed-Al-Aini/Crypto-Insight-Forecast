"""Forecasting page components."""
import streamlit as st

def render_forecasting(forecast=None):
    st.subheader("Forecasting")
    if forecast is None:
        st.warning("Forecasting is not available yet.")
        return
    st.write(forecast)
