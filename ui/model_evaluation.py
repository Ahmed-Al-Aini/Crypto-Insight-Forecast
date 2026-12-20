"""Model evaluation page components."""
import streamlit as st

def render_model_evaluation(metrics=None):
    st.subheader("Model Evaluation")
    if metrics is None:
        st.warning("Model evaluation is not available yet.")
        return
    st.dataframe(metrics, use_container_width=True)
