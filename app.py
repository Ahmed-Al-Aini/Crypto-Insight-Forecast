"""Application entry point for Crypto Insight Forecast."""
import streamlit as st

from ui.dashboard import render_dashboard

st.set_page_config(
    page_title="Crypto Insight Forecast",
    page_icon="📈",
    layout="wide",
)

def main():
    render_dashboard()

if __name__ == "__main__":
    main()
