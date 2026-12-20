import streamlit as st
import pandas as pd
from ui.common import page_header, panel_open, panel_close, run_and_display, function_hint

def render():
    page_header("بيانات السوق والأسعار", "استعراض بيانات العملات والأسعار المباشرة وإدارة البيانات التاريخية.")
    c1,c2,c3=st.columns([1.3,1,1])
    with c1: symbol=st.text_input("رمز العملة", "BTC/USDT")
    with c2: timeframe=st.selectbox("الإطار الزمني",["1m","5m","15m","1h","4h","1d","1w"],index=5)
    with c3: limit=st.number_input("عدد السجلات",min_value=10,max_value=5000,value=500,step=10)
    p1,p2=st.columns(2)
    with p1:
        function_hint("fetch_live_prices")
        if st.button("تحديث السعر المباشر",use_container_width=True):
            run_and_display("fetch_live_prices",symbols=[symbol])
    with p2:
        function_hint("fetch_market_data")
        if st.button("جلب البيانات التاريخية",use_container_width=True):
            result=run_and_display("fetch_market_data",symbol=symbol,timeframe=timeframe,limit=int(limit))
            if result["ok"]:
                st.session_state["market_data_result"]=result["data"]
                st.session_state["market_data_symbol"]=symbol
    panel_open("جدول بيانات السوق","البيانات التي تم جلبها من المصدر الفعلي")
    data=st.session_state.get("market_data_result")
    if isinstance(data,pd.DataFrame):
        st.dataframe(data,use_container_width=True,hide_index=True)
        st.caption(f"عدد السجلات: {len(data)}")
    elif data is not None:
        st.write(data)
    else:
        st.markdown('<div class="empty">لم يتم جلب بيانات بعد. استخدم أزرار الجلب أعلاه بعد توفر دوال عضو البيانات.</div>',unsafe_allow_html=True)
    panel_close()
    panel_open("تنظيف البيانات والتحقق","تنفيذ عمليات الجودة قبل التحليل")
    x,y=st.columns(2)
    with x:
        function_hint("clean_market_data")
        if st.button("تنظيف البيانات",use_container_width=True):
            run_and_display("clean_market_data",data=st.session_state.get("market_data_result"))
    with y:
        function_hint("validate_market_data")
        if st.button("التحقق من جودة البيانات",use_container_width=True):
            run_and_display("validate_market_data",data=st.session_state.get("market_data_result"))
    panel_close()
