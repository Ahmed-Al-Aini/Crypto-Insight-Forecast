"""Reports page components."""
import streamlit as st

def render_reports(report=None):
    st.subheader("Reports")
    if report is None:
        st.warning("No report has been generated yet.")
        return
    st.write(report)
