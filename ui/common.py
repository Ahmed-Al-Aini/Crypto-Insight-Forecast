import streamlit as st
import pandas as pd
from services.application_service import safe_call, get_team_status

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
:root{--bg:#080d12;--panel:#111c24;--line:#263640;--text:#e8f0f4;--muted:#91a2ad;--green:#00d69a;--red:#ff6377;--blue:#5aa9ff}
html,body,[class*="css"]{font-family:'IBM Plex Sans Arabic',sans-serif}
.stApp{background:radial-gradient(ellipse at 80% 0%,#102a28 0%,#080d12 45%);color:var(--text)}
[data-testid="stSidebar"]{background:#0b1218;border-left:1px solid var(--line)}
.block-container{max-width:1500px;padding-top:1.6rem;padding-bottom:3rem}
h1,h2,h3,p,label{color:var(--text)}
.brand{display:flex;gap:11px;align-items:center;margin:5px 0 25px}
.brand-icon{height:42px;width:42px;border-radius:14px;background:linear-gradient(135deg,#00d69a,#087d68);display:grid;place-items:center;color:#03130f;font-size:23px;font-weight:800}
.brand-title{font-size:16px;font-weight:800}.brand-sub{font-size:10px;color:#8da0aa}
.kicker{font-size:11px;color:var(--green);font-weight:700;letter-spacing:1.1px}
.page-title{font-size:29px;font-weight:800;margin:3px 0}
.page-subtitle{font-size:13px;color:var(--muted);margin-bottom:22px}
.panel{background:linear-gradient(145deg,#121e26,#0e171e);border:1px solid var(--line);border-radius:17px;padding:18px;margin-bottom:15px}
.panel-title{font-weight:700;font-size:16px}.panel-hint{font-size:11px;color:var(--muted);margin:3px 0 14px}
.metric{background:linear-gradient(145deg,#14232b,#101920);border:1px solid #2a3b45;border-radius:15px;padding:16px;min-height:110px}
.metric-label{font-size:11px;color:#9aabb5}.metric-value{font-size:23px;font-weight:800;margin-top:10px}
.metric-note{font-size:10px;color:#82949f;margin-top:6px}
.empty{border:1px dashed #354853;border-radius:13px;padding:20px;text-align:center;color:#98a9b3;background:#0c151b;font-size:12px}
.tag{display:inline-block;padding:5px 10px;border:1px solid #285345;border-radius:999px;background:#0c2b23;color:#8af0ce;font-size:10px}
div[data-testid="stButton"]>button{background:#073e33;color:#e1fff6;border:1px solid #18775f;border-radius:10px;font-weight:700;min-height:40px}
div[data-testid="stButton"]>button:hover{background:#095744;border-color:#00d69a}
div[data-testid="stTextInput"] input,div[data-testid="stSelectbox"]>div>div,div[data-testid="stNumberInput"] input{background:#101a21;color:#edf5f8;border-color:#2b3d47;border-radius:9px}
hr{border-color:#263640}
.small-muted{font-size:11px;color:#8396a1}
</style>
"""

def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)

def render_sidebar(pages):
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-icon">₿</div><div><div class="brand-title">CRYPTO INSIGHT</div><div class="brand-sub">FORECAST & ANALYTICS</div></div></div>', unsafe_allow_html=True)
        st.markdown("#### مساحة العمل")
        selected = st.radio("التنقل", pages, label_visibility="collapsed", key="main_navigation")
        st.divider()
        st.markdown("**حالة تكامل الفريق**")
        status = get_team_status()
        total = sum(len(m["functions"]) for m in status.values())
        ready = sum(1 for m in status.values() for f in m["functions"] if f["status"] == "available")
        st.caption(f"{ready} من {total} دالة متاحة")
        st.progress(ready / total if total else 0)
        st.caption("Crypto Insight Forecast · Graduation Project")
    return selected

def page_header(title, subtitle, section="ANALYTICS WORKSPACE"):
    st.markdown(f'<div class="kicker">{section}</div><div class="page-title">{title}</div><div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def panel_open(title, hint=""):
    st.markdown(f'<div class="panel"><div class="panel-title">{title}</div><div class="panel-hint">{hint}</div>', unsafe_allow_html=True)

def panel_close():
    st.markdown("</div>", unsafe_allow_html=True)

def metric_card(label, value="—", note="بانتظار البيانات"):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def display_data(data, empty_message="لا توجد بيانات متاحة للعرض حالياً."):
    if data is None:
        st.markdown(f'<div class="empty">{empty_message}</div>', unsafe_allow_html=True)
    elif isinstance(data, pd.DataFrame):
        if data.empty:
            st.markdown(f'<div class="empty">{empty_message}</div>', unsafe_allow_html=True)
        else:
            st.dataframe(data, use_container_width=True, hide_index=True)
    elif isinstance(data, dict):
        st.json(data)
    elif isinstance(data, (list, tuple)):
        try:
            st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
        except Exception:
            st.write(data)
    else:
        st.write(data)

def run_and_display(function_name, *args, empty_message=None, **kwargs):
    with st.spinner("جارٍ تنفيذ العملية..."):
        result = safe_call(function_name, *args, **kwargs)
    if result["ok"]:
        st.success(result["message"])
        display_data(result["data"], empty_message or "أعادت الدالة نتيجة فارغة.")
    else:
        if result["status"] == "runtime_error":
            st.error(result["message"])
        elif result["status"] == "empty":
            st.warning(result["message"])
        else:
            st.info("هذه الوظيفة غير متاحة حالياً. " + result["message"])
    return result

def function_hint(name):
    from services.application_service import check_function
    item = check_function(name)
    labels = {"available":"متاحة", "missing":"لم تُسلّم بعد", "placeholder":"قيد التطوير"}
    state = labels.get(item["status"], item["status"])
    color = "success" if item["status"] == "available" else "secondary"
    st.caption(f"الدالة: `{name}` · الحالة: {state}")
