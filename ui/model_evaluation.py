import pandas as pd
import streamlit as st

from ui.common import function_hint, page_header, panel_close, panel_open, run_and_display

DATA_KEY = "market_data_result"
PREPARED_KEY = "prepared_training_data"
MODELS_KEY = "trained_models"
METRICS_KEY = "model_evaluation_result"


def _prepared_mapping(value):
    return value if isinstance(value, dict) else {}


def render():
    page_header(
        "تقييم النماذج",
        "تجهيز بيانات السلسلة الزمنية ثم تدريب النماذج وتقييمها عند توفر العقود.",
    )
    data = st.session_state.get(DATA_KEY)
    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("حمّل بيانات السوق من صفحة «بيانات السوق» أولاً.")
        return

    default_target = "Close" if "Close" in data.columns else "close"
    target_options = list(data.columns)
    target_index = target_options.index(default_target) if default_target in target_options else 0
    target_column = st.selectbox("عمود الهدف", target_options, index=target_index)

    panel_open("تجهيز بيانات التدريب", "الناتج المطلوب وفق عقد التجهيز هو X/y مع التقسيم الزمني")
    function_hint("prepare_training_data")
    if st.button("تجهيز البيانات", use_container_width=True):
        result = run_and_display(
            "prepare_training_data", data=data, target_column=target_column
        )
        if result["ok"]:
            st.session_state[PREPARED_KEY] = result["data"]
    panel_close()

    prepared = _prepared_mapping(st.session_state.get(PREPARED_KEY))
    required_train = ("X_train", "y_train")
    required_test = ("X_test", "y_test")
    has_train_split = all(key in prepared for key in required_train)
    has_test_split = all(key in prepared for key in required_test)

    panel_open("تدريب النماذج", "يُتاح التدريب عندما يعيد التجهيز X_train وy_train")
    function_hint("train_models")
    if not has_train_split:
        st.info(
            "أكمل تنفيذ تجهيز البيانات واتفق مع عضو تعلم الآلة على مفاتيح "
            "X_train وy_train في نتيجة الدالة قبل تفعيل التدريب."
        )
    if st.button("تدريب النماذج", disabled=not has_train_split, use_container_width=True):
        result = run_and_display(
            "train_models",
            X_train=prepared["X_train"],
            y_train=prepared["y_train"],
        )
        if result["ok"]:
            st.session_state[MODELS_KEY] = result["data"]
    panel_close()

    panel_open("تقييم النماذج", "يُتاح التقييم عند توفر النماذج ومجموعة الاختبار")
    function_hint("evaluate_models")
    models = st.session_state.get(MODELS_KEY)
    has_models = models is not None
    can_evaluate = has_models and has_test_split
    if not can_evaluate:
        st.info(
            "يلزم تسليم النماذج ومفاتيح X_test وy_test قبل استدعاء التقييم؛ "
            "لن تُمرر مدخلات ناقصة إلى الدالة."
        )
    if st.button("تقييم النماذج", disabled=not can_evaluate, use_container_width=True):
        result = run_and_display(
            "evaluate_models",
            models=models,
            X_test=prepared["X_test"],
            y_test=prepared["y_test"],
        )
        if result["ok"]:
            st.session_state[METRICS_KEY] = result["data"]
    panel_close()

    panel_open("مقاييس الأداء", "آخر نتيجة تقييم في الجلسة الحالية")
    metrics = st.session_state.get(METRICS_KEY)
    if metrics is None:
        st.info("لا توجد نتائج تقييم بعد.")
    elif isinstance(metrics, pd.DataFrame):
        st.dataframe(metrics, use_container_width=True, hide_index=True)
    elif isinstance(metrics, dict):
        st.json(metrics)
    else:
        st.write(metrics)
    panel_close()
