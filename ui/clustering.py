"""Clustering page components."""
import streamlit as st

def render_clustering(result=None):
    st.subheader("Market Clustering")
    if result is None:
        st.warning("Clustering is not available yet.")
        return
    st.write(result)
