import pandas as pd
import streamlit as st

from ui.common import function_hint, page_header, panel_close, panel_open, run_and_display

DATA_KEY = "market_data_result"
RESULT_KEY = "clustering_result"


def render():
    page_header(
        "التجميع الذكي",
        "تشغيل التجميع على بيانات السوق المحملة وعرض النتائج.",
    )
    data = st.session_state.get(DATA_KEY)
    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("حمّل بيانات السوق من صفحة «بيانات السوق» أولاً.")
        return

    n_clusters = st.slider("عدد المجموعات", min_value=2, max_value=12, value=3)
    panel_open("إعدادات التجميع", "يرسل عدد المجموعات والبيانات وفق العقد المعتمد")
    function_hint("cluster_market")
    if st.button("تنفيذ التجميع", use_container_width=True):
        result = run_and_display(
            "cluster_market", data=data, n_clusters=n_clusters
        )
        if result["ok"]:
            st.session_state[RESULT_KEY] = result["data"]
    panel_close()

    panel_open("نتائج التجميع", "آخر نتيجة ناجحة في الجلسة الحالية")
    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.info("لا توجد نتيجة تجميع بعد.")
    elif isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True, hide_index=True)
    elif isinstance(result, dict):
        st.json(result)
    else:
        st.write(result)
    panel_close()
