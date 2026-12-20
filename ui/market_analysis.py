import streamlit as st
from ui.common import page_header,panel_open,panel_close,run_and_display,function_hint

def render():
    page_header("تحليل السوق","فهم اتجاهات السوق والعوائد والتقلبات واستخلاص ملخصات قابلة للقياس.")
    a,b=st.columns(2)
    with a: symbol=st.text_input("رمز العملة","BTC/USDT",key="ma_symbol")
    with b: period=st.selectbox("الفترة التحليلية",["7d","30d","90d","180d","1y"])
    actions=[
        ("get_market_summary","إنشاء ملخص السوق"),
        ("analyze_market_trend","تحليل اتجاه السوق"),
        ("calculate_volatility","حساب التقلب"),
        ("calculate_returns","حساب العوائد"),
    ]
    for i in range(0,len(actions),2):
        cols=st.columns(2)
        for col,(fn,label) in zip(cols,actions[i:i+2]):
            with col:
                panel_open(label,"تحليل مستقل يمكن تشغيله عند توفر الدالة")
                function_hint(fn)
                if st.button(label,key=f"run_{fn}",use_container_width=True):
                    run_and_display(fn,symbol=symbol,period=period)
                panel_close()
    panel_open("ملخص نتائج التحليل","سيتم تجميع مؤشرات الاتجاه والعوائد والتقلب هنا")
    st.markdown('<div class="empty">بانتظار تنفيذ عمليات التحليل.</div>',unsafe_allow_html=True)
    panel_close()
