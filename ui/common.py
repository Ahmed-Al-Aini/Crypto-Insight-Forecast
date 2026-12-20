import streamlit as st
import pandas as pd
from services.application_service import safe_call, check_function

def page_header(title: str, description: str):
    st.title(title)
    st.caption(description)

def show_call_result(result: dict, title: str = "نتيجة التنفيذ"):
    if result["ok"]:
        st.success(result["message"])
        data = result["data"]
        if isinstance(data, pd.DataFrame):
            st.dataframe(data, use_container_width=True)
        elif isinstance(data, dict):
            st.json(data)
        elif isinstance(data, (list, tuple)):
            try:
                st.dataframe(pd.DataFrame(data), use_container_width=True)
            except Exception:
                st.write(data)
        else:
            st.write(data)
    else:
        status = result.get("status", "missing")
        if status == "runtime_error":
            st.error(result["message"])
        elif status == "empty":
            st.warning(result["message"])
        else:
            st.info(f"غير متاح حالياً — {result['message']}")

def run_action(function_name: str, *args, **kwargs):
    result = safe_call(function_name, *args, **kwargs)
    show_call_result(result)
    return result

def function_status(function_name: str):
    item = check_function(function_name)
    labels = {"available": "متاحة", "missing": "لم تُسلّم بعد", "placeholder": "قيد التطوير"}
    if item["status"] == "available":
        st.caption(f"حالة الدالة: {labels['available']}")
    else:
        st.caption(f"حالة الدالة: {labels.get(item['status'], item['status'])}")
