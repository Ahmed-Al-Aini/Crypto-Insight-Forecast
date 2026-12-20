import pandas as pd
import streamlit as st

from ui.common import function_hint, page_header, panel_close, panel_open, run_and_display

DATA_KEY = "market_data_result"
RESULT_KEY = "market_analysis_result"


def render():
    page_header(
        "تحليل السوق",
        "تحليل البيانات الحالية وإظهار ملخص السوق الناتج عن وحدة التحليل.",
    )
    data = st.session_state.get(DATA_KEY)
    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("حمّل بيانات السوق من صفحة «بيانات السوق» أولاً.")
        return

    panel_open("تحليل السوق", "العقد المعتمد يستقبل DataFrame واحداً")
    function_hint("analyze_market")
    if st.button("تنفيذ تحليل السوق", use_container_width=True):
        result = run_and_display("analyze_market", data=data)
        if result["ok"]:
            st.session_state[RESULT_KEY] = result["data"]
    panel_close()

    panel_open("النتيجة", "آخر نتيجة تحليل في الجلسة الحالية")
    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.info("لا يوجد تحليل بعد.")
    elif isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True, hide_index=True)
    elif isinstance(result, dict):
        st.json(result)
    else:
        st.write(result)
    panel_close()
