import pandas as pd
import streamlit as st

from services.application_service import get_team_status
from ui.common import metric_card, page_header, panel_close, panel_open

DATA_KEY = "market_data_result"


def _column(frame, *candidates):
    return next((name for name in candidates if name in frame.columns), None)


def _market_metrics(data):
    if not isinstance(data, pd.DataFrame) or data.empty:
        return {
            "price": "—",
            "change": "—",
            "volume": "—",
            "rows": "—",
            "notes": "حمّل بيانات السوق لعرض المؤشرات.",
        }

    close_column = _column(data, "Close", "close")
    volume_column = _column(data, "Volume", "volume")
    if close_column is None:
        return {
            "price": "—",
            "change": "—",
            "volume": "—",
            "rows": f"{len(data):,}",
            "notes": "لا يوجد عمود إغلاق معروف في البيانات.",
        }

    closes = pd.to_numeric(data[close_column], errors="coerce").dropna()
    if closes.empty:
        price, change = "—", "—"
    else:
        price = f"{closes.iloc[-1]:,.4f}"
        change = "—"
        if len(closes) > 1 and closes.iloc[-2] != 0:
            pct_change = (closes.iloc[-1] / closes.iloc[-2] - 1) * 100
            change = f"{pct_change:+.2f}%"

    volume = "—"
    if volume_column is not None:
        volumes = pd.to_numeric(data[volume_column], errors="coerce").dropna()
        if not volumes.empty:
            volume = f"{volumes.iloc[-1]:,.0f}"

    return {
        "price": price,
        "change": change,
        "volume": volume,
        "rows": f"{len(data):,}",
        "notes": "القيم محسوبة من آخر سجل محمل.",
    }


def _render_price_chart(data):
    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("حمّل بيانات السوق لعرض الرسم التاريخي.")
        return

    close_column = _column(data, "Close", "close")
    if close_column is None:
        st.warning("تعذر رسم السعر: عمود الإغلاق غير موجود.")
        return

    chart = data.copy()
    chart[close_column] = pd.to_numeric(chart[close_column], errors="coerce")
    date_column = _column(chart, "Date", "date", "timestamp", "Timestamp")
    if date_column is not None:
        chart[date_column] = pd.to_datetime(chart[date_column], errors="coerce", utc=True)
        chart = chart.dropna(subset=[date_column, close_column])
        chart = chart.set_index(date_column)[[close_column]]
    else:
        chart = chart[[close_column]].dropna()

    if chart.empty:
        st.info("لا توجد قيم إغلاق صالحة للرسم.")
    else:
        st.line_chart(chart, height=280, use_container_width=True)


def render():
    data = st.session_state.get(DATA_KEY)
    symbol = st.session_state.get("market_data_symbol", "—")
    metrics = _market_metrics(data)

    page_header(
        "لوحة التحكم الرئيسية",
        "ملخص البيانات والتحليلات المتاحة في الجلسة الحالية.",
        "CRYPTO INSIGHT · MARKET WORKSPACE",
    )

    col_price, col_change, col_volume, col_rows = st.columns(4)
    cards = [
        (col_price, "آخر سعر إغلاق", metrics["price"], f"الأصل: {symbol}"),
        (col_change, "التغير في آخر فترة", metrics["change"], metrics["notes"]),
        (col_volume, "حجم آخر سجل", metrics["volume"], "من البيانات المحملة"),
        (col_rows, "عدد السجلات", metrics["rows"], "حجم المجموعة الحالية"),
    ]
    for column, label, value, note in cards:
        with column:
            metric_card(label, value, note)

    chart_col, forecast_col = st.columns([1.7, 1])
    with chart_col:
        panel_open("أداء السعر", "من بيانات الإغلاق الموجودة في الجلسة")
        _render_price_chart(data)
        panel_close()

    with forecast_col:
        panel_open("ملخص التنبؤ", "آخر نتيجة أنتجها نموذج مكتمل")
        forecast = st.session_state.get("forecast_result")
        if forecast is None:
            st.info("لا يوجد توقع محفوظ في الجلسة حتى الآن.")
        elif isinstance(forecast, pd.DataFrame):
            st.dataframe(forecast, use_container_width=True, hide_index=True)
        elif isinstance(forecast, dict):
            st.json(forecast)
        else:
            st.write(forecast)
        panel_close()

    panel_open("حالة تكامل الفريق", "تُعرض حالة تنفيذ الدوال المسجلة فقط")
    status = get_team_status()
    status_columns = st.columns(3)
    for column, key in zip(status_columns, ("data", "analysis", "ml")):
        member = status[key]
        total = len(member["functions"])
        ready = sum(item["status"] == "available" for item in member["functions"])
        with column:
            st.markdown(f"**{member['label']}**")
            st.caption(f"{ready} من {total} دوال متاحة")
            st.progress(ready / total if total else 0)
    panel_close()
