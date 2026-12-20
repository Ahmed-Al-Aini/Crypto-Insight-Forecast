import pandas as pd
import streamlit as st

from ui.common import function_hint, page_header, panel_close, panel_open, run_and_display

DATA_KEY = "market_data_result"
RESULT_KEY = "technical_analysis_result"


def render():
    page_header(
        "التحليل الفني",
        "حساب المؤشرات الفنية للبيانات المحملة وعرض النتائج.",
    )
    data = st.session_state.get(DATA_KEY)
    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("حمّل بيانات السوق من صفحة «بيانات السوق» أولاً.")
        return

    panel_open("المؤشرات الفنية", "يستقبل التحليل بيانات السوق الحالية")
    function_hint("calculate_technical_indicators")
    if st.button("حساب المؤشرات الفنية", use_container_width=True):
        result = run_and_display("calculate_technical_indicators", data=data)
        if result["ok"]:
            st.session_state[RESULT_KEY] = result["data"]
    panel_close()

    panel_open("نتائج المؤشرات", "آخر نتيجة ناجحة في الجلسة الحالية")
    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.info("لا توجد نتيجة بعد. شغّل حساب المؤشرات أعلاه.")
    elif isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True, hide_index=True)
    else:
        st.write(result)
    panel_close()
