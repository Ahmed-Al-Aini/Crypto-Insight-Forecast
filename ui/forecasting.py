import streamlit as st
import pandas as pd
from ui.common import page_header,panel_open,panel_close,run_and_display,function_hint

def render():
    page_header("التنبؤ بالأسعار","توليد توقعات مستقبلية بالاعتماد على النماذج المدربة والبيانات التاريخية.")
    a,b,c=st.columns(3)
    with a: symbol=st.text_input("العملة","BTC/USDT",key="forecast_symbol")
    with b: horizon=st.number_input("عدد الفترات المستقبلية",min_value=1,max_value=365,value=30)
    with c: interval=st.selectbox("وحدة التنبؤ",["يوم","ساعة","أسبوع"])
    panel_open("إعدادات التنبؤ","حدد العملة والأفق الزمني قبل إنشاء التوقع")
    st.caption("يجب أن تتفق وحدة الأفق الزمني مع ما تدعمه دالة التنبؤ في طبقة تعلم الآلة.")
    function_hint("generate_forecast")
    if st.button("إنشاء التنبؤ",use_container_width=True):
        result=run_and_display("generate_forecast",symbol=symbol,horizon=int(horizon),interval=interval)
        if result["ok"]:
            st.session_state["forecast_result"]=result["data"]
    panel_close()
    panel_open("الرسم البياني للتنبؤ","مقارنة التاريخي بالتوقع المستقبلي")
    forecast=st.session_state.get("forecast_result")
    if isinstance(forecast,pd.DataFrame) and not forecast.empty:
        st.dataframe(forecast,use_container_width=True,hide_index=True)
        numeric=[c for c in forecast.columns if pd.api.types.is_numeric_dtype(forecast[c])]
        if numeric: st.line_chart(forecast.set_index(forecast.columns[0])[numeric],use_container_width=True)
    elif forecast is not None:
        st.write(forecast)
    else:
        st.markdown('<div class="empty">لا يوجد تنبؤ متاح بعد. ستظهر القيم المتوقعة بعد تنفيذ النموذج.</div>',unsafe_allow_html=True)
    panel_close()
    panel_open("نطاقات التنبؤ","عرض حدود التوقع وعدم اليقين إذا كانت متاحة")
    function_hint("get_forecast_intervals")
    if st.button("تحميل نطاقات التنبؤ",use_container_width=True):
        run_and_display("get_forecast_intervals",symbol=symbol,horizon=int(horizon))
    panel_close()
