import pandas as pd
import streamlit as st

from ui.common import page_header, panel_close, panel_open

DATA_KEY = "market_data_result"
SYMBOL_KEY = "market_data_symbol"


def render():
    page_header(
        "التقارير والتنزيل",
        "تنزيل البيانات المحملة بصيغة CSV لاستخدامها في التقارير.",
    )
    data = st.session_state.get(DATA_KEY)
    symbol = st.session_state.get(SYMBOL_KEY, "market_data")

    panel_open("تصدير بيانات السوق", "يُجهز ملف CSV من البيانات الموجودة في الجلسة")
    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("حمّل بيانات السوق من صفحة «بيانات السوق» أولاً.")
    else:
        payload = data.to_csv(index=False).encode("utf-8-sig")
        safe_symbol = str(symbol).replace("/", "_").replace("\\", "_")
        st.download_button(
            "تنزيل البيانات CSV",
            data=payload,
            file_name=f"{safe_symbol}_market_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"سيتم تنزيل {len(data):,} سجل.")
    panel_close()

    panel_open("التقارير", "لا ينشئ هذا القسم قيماً تحليلية غير متاحة")
    st.info("يمكن إضافة تجميع تقارير التحليل بعد اعتماد مخرجات العقود النهائية.")
    panel_close()
