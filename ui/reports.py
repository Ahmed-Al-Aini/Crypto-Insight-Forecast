import streamlit as st
import pandas as pd
from ui.common import page_header,panel_open,panel_close,run_and_display,function_hint

def render():
    page_header("التقارير والتنزيل","تجهيز مخرجات التحليل والتنبؤ وتصدير البيانات لاستخدامها في التقارير.")
    a,b=st.columns(2)
    with a: symbol=st.text_input("رمز العملة","BTC/USDT",key="report_symbol")
    with b: format_type=st.selectbox("صيغة التصدير",["CSV"])
    panel_open("تصدير بيانات السوق","تنزيل البيانات الخام أو المعالجة بعد توفر دالة التصدير")
    function_hint("export_market_data")
    if st.button("تجهيز ملف البيانات",use_container_width=True):
        result=run_and_display("export_market_data",symbol=symbol,format=format_type.lower())
        if result["ok"]:
            data=result["data"]
            if isinstance(data,pd.DataFrame):
                csv=data.to_csv(index=False).encode("utf-8-sig")
                st.download_button("تنزيل CSV",csv,file_name=f"{symbol.replace('/','_')}_market_data.csv",mime="text/csv")
            elif isinstance(data,(str,bytes)):
                payload=data.encode("utf-8-sig") if isinstance(data,str) else data
                st.download_button("تنزيل CSV",payload,file_name=f"{symbol.replace('/','_')}_market_data.csv",mime="text/csv")
            else:
                st.warning("صيغة المخرجات الحالية ليست DataFrame أو نص CSV أو bytes. يجب مطابقة عقد التصدير.")
    panel_close()
    panel_open("تقرير التحليل والتنبؤ","مكان مخصص لتجميع نتائج التحليل ومقاييس النماذج")
    st.markdown('<div class="empty">سيتم تفعيل إنشاء التقارير بعد تحديد مخرجات التحليل والتنبؤ النهائية.</div>',unsafe_allow_html=True)
    panel_close()
