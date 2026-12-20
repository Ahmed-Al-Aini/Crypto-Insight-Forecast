import streamlit as st
from ui.common import page_header,panel_open,panel_close,run_and_display,function_hint

def render():
    page_header("التجميع الذكي","اكتشاف مجموعات العملات المتشابهة وأنماط السوق باستخدام خوارزميات التجميع.")
    a,b,c=st.columns(3)
    with a: algorithm=st.selectbox("الخوارزمية",["K-Means","Hierarchical","DBSCAN"])
    with b: clusters=st.slider("عدد المجموعات",2,12,4)
    with c: features=st.multiselect("الخصائص",["Returns","Volatility","Volume","RSI","Market Cap"],default=["Returns","Volatility","Volume"])
    panel_open("إعدادات التجميع","حدد الخصائص والمعاملات قبل تنفيذ الخوارزمية")
    st.caption("سيتم تمرير خيارات الواجهة إلى دالة التجميع بعد اعتماد توقيعها النهائي مع عضو التحليل.")
    function_hint("run_clustering")
    if st.button("تنفيذ التجميع",use_container_width=True):
        run_and_display("run_clustering",algorithm=algorithm,n_clusters=clusters,features=features)
    panel_close()
    panel_open("خصائص المجموعات","ملخص إحصائي لكل مجموعة")
    function_hint("get_cluster_profiles")
    if st.button("تحميل خصائص المجموعات",use_container_width=True):
        run_and_display("get_cluster_profiles")
    st.markdown('<div class="empty">ستظهر نتائج التجميع وتوزيع المجموعات هنا بعد تنفيذ الخوارزمية.</div>',unsafe_allow_html=True)
    panel_close()
