import streamlit as st
from ui.common import page_header,panel_open,panel_close,run_and_display,function_hint

def render():
    page_header("تقييم النماذج","قياس جودة نماذج التعلم الآلي ومقارنة أدائها على بيانات اختبار زمنية.")
    panel_open("تشغيل التقييم","تقييم النماذج التي تم تدريبها")
    function_hint("evaluate_models")
    if st.button("تقييم جميع النماذج",use_container_width=True):
        run_and_display("evaluate_models")
    panel_close()
    panel_open("مقاييس الأداء","المقاييس المتوقعة عند توفر مخرجات التقييم")
    st.markdown("`MAE` · `RMSE` · `MAPE` · `R²` · `Directional Accuracy`")
    function_hint("get_model_metrics")
    if st.button("عرض مقاييس النماذج",use_container_width=True):
        run_and_display("get_model_metrics")
    st.markdown('<div class="empty">لا توجد نتائج تقييم متاحة بعد. ستظهر المقارنة والرسوم عند تسليم وظائف التقييم.</div>',unsafe_allow_html=True)
    panel_close()
