"""Market data page components."""
import streamlit as st

def render_market_data(data=None):
    st.subheader("Market Data")
    if data is None:
        st.warning("Market data is not available yet.")
        return
    st.dataframe(data, use_container_width=True)
