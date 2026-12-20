import pandas as pd
import streamlit as st

from ui.common import (
    function_hint,
    page_header,
    panel_close,
    panel_open,
    run_and_display,
)

DATA_KEY = "market_data_result"
SYMBOL_KEY = "market_data_symbol"


def render():
    page_header(
        "بيانات السوق والأسعار",
        "جلب البيانات التاريخية وتنظيفها وحفظها أو تحميلها للتحليل.",
    )
    col_symbol, col_period = st.columns([1.4, 1])
    with col_symbol:
        symbol = st.text_input("رمز الأصل", "BTC-USD", key="market_data_symbol_input")
    with col_period:
        period = st.selectbox(
            "الفترة التاريخية",
            ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
            index=3,
        )

    fetch_col, load_col = st.columns(2)
    with fetch_col:
        function_hint("fetch_market_data")
        if st.button("جلب البيانات التاريخية", use_container_width=True):
            result = run_and_display(
                "fetch_market_data", symbol=symbol.strip(), period=period
            )
            if result["ok"] and isinstance(result["data"], pd.DataFrame):
                st.session_state[DATA_KEY] = result["data"]
                st.session_state[SYMBOL_KEY] = symbol.strip()
            elif result["ok"]:
                st.warning("نوع نتيجة الجلب ليس DataFrame؛ راجع عقد البيانات.")
    with load_col:
        function_hint("load_market_data")
        if st.button("تحميل البيانات المحفوظة", use_container_width=True):
            result = run_and_display("load_market_data", symbol=symbol.strip())
            if result["ok"] and isinstance(result["data"], pd.DataFrame):
                st.session_state[DATA_KEY] = result["data"]
                st.session_state[SYMBOL_KEY] = symbol.strip()
            elif result["ok"]:
                st.warning("نوع نتيجة التحميل ليس DataFrame؛ راجع عقد البيانات.")

    data = st.session_state.get(DATA_KEY)
    panel_open("البيانات الحالية", "المجموعة المستخدمة في بقية صفحات التحليل")
    if isinstance(data, pd.DataFrame) and not data.empty:
        st.dataframe(data, use_container_width=True, hide_index=True)
        st.caption(
            f"الأصل: {st.session_state.get(SYMBOL_KEY, symbol)} · "
            f"عدد السجلات: {len(data):,}"
        )
    else:
        st.info("لا توجد بيانات محملة. اجلب بيانات أو حمّلها من قاعدة البيانات أولاً.")
    panel_close()

    clean_col, save_col = st.columns(2)
    with clean_col:
        function_hint("clean_market_data")
        if st.button("تنظيف البيانات الحالية", use_container_width=True):
            current_data = st.session_state.get(DATA_KEY)
            if not isinstance(current_data, pd.DataFrame) or current_data.empty:
                st.warning("حمّل بيانات السوق قبل تشغيل التنظيف.")
            else:
                result = run_and_display("clean_market_data", data=current_data)
                if result["ok"] and isinstance(result["data"], pd.DataFrame):
                    st.session_state[DATA_KEY] = result["data"]
                elif result["ok"]:
                    st.warning("نوع نتيجة التنظيف ليس DataFrame؛ راجع عقد البيانات.")
    with save_col:
        function_hint("save_market_data")
        if st.button("حفظ البيانات الحالية", use_container_width=True):
            current_data = st.session_state.get(DATA_KEY)
            if not isinstance(current_data, pd.DataFrame) or current_data.empty:
                st.warning("لا توجد بيانات لحفظها.")
            else:
                run_and_display("save_market_data", data=current_data)
