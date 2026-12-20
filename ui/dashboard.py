import streamlit as st
from services.application_service import get_team_status
from ui.common import page_header, metric_card, panel_open, panel_close

def render():
    page_header("لوحة التحكم الرئيسية", "نظرة شاملة على السوق والتحليلات والتنبؤات في مكان واحد.", "MARKET INTELLIGENCE PLATFORM")
    a,b,c,d = st.columns(4)
    for col, label, note in [(a,"سعر العملة المحددة","يتطلب بيانات الأسعار"),(b,"التغير خلال 24 ساعة","يتطلب بيانات مباشرة"),(c,"حجم التداول","يتطلب بيانات السوق"),(d,"العملات المدعومة","يتطلب قائمة العملات")]:
        with col: metric_card(label,"—",note)
    left,right = st.columns([1.7,1])
    with left:
        panel_open("أداء السعر","الرسم التاريخي للعملة المحددة")
        st.markdown('<div class="empty">ستظهر بيانات السعر والرسم البياني بعد ربط مصدر البيانات.</div>',unsafe_allow_html=True)
        panel_close()
    with right:
        panel_open("ملخص التنبؤ الذكي","آخر نتائج نموذج التنبؤ")
        st.markdown('<div class="empty">ستظهر التوقعات بعد تدريب النموذج وربط دالة التنبؤ.</div>',unsafe_allow_html=True)
        panel_close()
    panel_open("حالة تكامل الفريق","حالة توفر وظائف أعضاء الفريق")
    status=get_team_status()
    cols=st.columns(3)
    for col,key in zip(cols,["data","analysis","ml"]):
        m=status[key]; total=len(m["functions"]); ready=sum(x["status"]=="available" for x in m["functions"])
        with col:
            st.markdown(f"**{m['label']}**")
            st.caption(f"{ready} / {total} دالة متاحة")
            st.progress(ready/total if total else 0)
    panel_close()
