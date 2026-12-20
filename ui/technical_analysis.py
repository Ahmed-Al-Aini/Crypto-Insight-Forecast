import streamlit as st
from ui.common import page_header,panel_open,panel_close,run_and_display,function_hint

def render():
    page_header("التحليل الفني","حساب المؤشرات الفنية ومتابعة إشارات السوق بناءً على البيانات التاريخية.")
    a,b,c=st.columns(3)
    with a: symbol=st.text_input("العملة","BTC/USDT",key="ta_symbol")
    with b: interval=st.selectbox("الفترة",["1h","4h","1d","1w"],index=2)
    with c: source=st.selectbox("نوع البيانات",["آخر بيانات محملة","جلب بيانات جديدة"])
    panel_open("المؤشرات الفنية","المؤشرات التي سيعيدها محرك التحليل الفني")
    st.markdown("`RSI` · `MACD` · `SMA` · `EMA` · `Bollinger Bands` · `ATR`")
    function_hint("calculate_technical_indicators")
    if st.button("حساب المؤشرات الفنية",use_container_width=True):
        run_and_display("calculate_technical_indicators",symbol=symbol,timeframe=interval)
    panel_close()
    panel_open("نتائج المؤشرات","تظهر هنا النتائج الرقمية والرسوم بعد التنفيذ")
    st.markdown('<div class="empty">لا توجد نتائج تحليل فني حتى الآن. ستظهر هنا جداول المؤشرات والرسوم المرتبطة بها عند ربط الدالة.</div>',unsafe_allow_html=True)
    panel_close()
