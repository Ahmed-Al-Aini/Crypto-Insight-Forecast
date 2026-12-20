"""Technical analysis page components."""
import streamlit as st

def render_technical_analysis(data=None):
    st.subheader("Technical Analysis")
    if data is None:
        st.warning("Technical analysis is not available yet.")
        return
    st.dataframe(data, use_container_width=True)
