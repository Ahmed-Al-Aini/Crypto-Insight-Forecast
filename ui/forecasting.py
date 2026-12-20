import pandas as pd
import streamlit as st

from ui.common import function_hint, page_header, panel_close, panel_open, run_and_display

RESULT_KEY = "forecast_result"


def render():
    page_header(
        "التنبؤ بالأسعار",
        "توليد توقع باستخدام نموذج وخصائص جاهزة من مسار تعلم الآلة.",
    )
    horizon = st.number_input(
        "عدد الفترات المستقبلية", min_value=1, max_value=365, value=1, step=1
    )
    panel_open("إعدادات التنبؤ", "يتطلب العقد نموذجاً مدرباً وخصائص توافقه")
    function_hint("forecast_prices")

    model = st.session_state.get("forecast_model")
    features = st.session_state.get("forecast_features")
    can_forecast = model is not None and features is not None
    if not can_forecast:
        st.info(
            "لم تُمرر الواجهة نموذجاً وخصائص متوافقة من مسار التدريب بعد. "
            "لن يتم إنشاء توقع بديل أو وهمي."
        )
    if st.button("إنشاء التوقع", disabled=not can_forecast, use_container_width=True):
        result = run_and_display(
            "forecast_prices", model=model, features=features, horizon=int(horizon)
        )
        if result["ok"]:
            st.session_state[RESULT_KEY] = result["data"]
    panel_close()

    panel_open("نتيجة التنبؤ", "آخر نتيجة ناجحة في الجلسة الحالية")
    forecast = st.session_state.get(RESULT_KEY)
    if forecast is None:
        st.info("لا يوجد توقع بعد.")
    elif isinstance(forecast, pd.DataFrame):
        st.dataframe(forecast, use_container_width=True, hide_index=True)
        numeric = [column for column in forecast if pd.api.types.is_numeric_dtype(forecast[column])]
        if numeric:
            st.line_chart(forecast[numeric], use_container_width=True)
    elif isinstance(forecast, dict):
        st.json(forecast)
    else:
        st.write(forecast)
    panel_close()
