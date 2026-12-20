from pathlib import Path

from streamlit.testing.v1 import AppTest


PAGES = [
    "لوحة التحكم",
    "بيانات السوق",
    "التحليل الفني",
    "تحليل السوق",
    "التجميع الذكي",
    "التنبؤ بالأسعار",
    "تقييم النماذج",
    "التقارير والتنزيل",
]


def test_all_ui_pages_render_without_streamlit_exceptions():
    app_path = Path(__file__).resolve().parents[2] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=10).run()
    assert not app.exception

    for page in PAGES:
        app.radio[0].set_value(page).run()
        assert not app.exception, f"تعذر عرض صفحة: {page}"
