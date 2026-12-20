import streamlit as st

from ui.clustering import render as render_clustering
from ui.common import apply_theme, render_sidebar
from ui.dashboard import render as render_dashboard
from ui.forecasting import render as render_forecasting
from ui.market_analysis import render as render_market_analysis
from ui.market_data import render as render_market_data
from ui.model_evaluation import render as render_evaluation
from ui.reports import render as render_reports
from ui.technical_analysis import render as render_technical

st.set_page_config(
    page_title="Crypto Insight Forecast",
    page_icon="₿",
    layout="wide",
)
apply_theme()

PAGES = {
    "لوحة التحكم": render_dashboard,
    "بيانات السوق": render_market_data,
    "التحليل الفني": render_technical,
    "تحليل السوق": render_market_analysis,
    "التجميع الذكي": render_clustering,
    "التنبؤ بالأسعار": render_forecasting,
    "تقييم النماذج": render_evaluation,
    "التقارير والتنزيل": render_reports,
}

selected_page = render_sidebar(list(PAGES))
render_page = PAGES.get(selected_page)
if render_page is None:
    st.error("تعذر تحديد الصفحة المطلوبة. حدّث الصفحة واخترها من القائمة الجانبية.")
else:
    render_page()
