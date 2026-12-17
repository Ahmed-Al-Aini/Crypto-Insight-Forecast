import streamlit as st
import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import fetch_market_data, fetch_max_history, clean_market_data
from src.features import make_supervised_dataset, make_latest_features
from src.models import (
    MODEL_INFO, MODEL_FAMILIES, get_models_by_family,
    evaluate_models_cv, fit_best_model, forecast_price,
    forecast_with_model, get_feature_importance,
)
from src.tuning import evaluate_models_tuned, TUNING_GRIDS
from src.walk_forward import (
    walk_forward_all_models, wfv_signal_accuracy, recommend_models_from_wfv,
)
from src.future_forecast import (
    predict_at_date, predict_all_models_at_date, compute_horizon,
)
from src.analysis import (
    run_clustering, make_price_chart, make_model_chart,
    make_prediction_chart, make_multi_model_forecast_chart,
    make_feature_importance_chart, make_future_forecast_chart,
    make_horizon_comparison_chart,
    make_wfv_fold_rmse_chart, make_wfv_actual_vs_pred_chart, make_wfv_summary_chart, detect_current_regime,
    )
from src.storage import (
    upsert_market_data, read_market_data, get_storage_stats,
    get_data_span, DB_PATH,
)
from src.live_prices import fetch_live_prices

st.set_page_config(page_title="Crypto Insight | Data Mining", page_icon="₿", layout="wide")
st.title("₿ Crypto Insight")
st.caption("تنقيب بيانات العملات الرقمية والتنبؤ بالأسعار — جلب مباشر + تخزين SQLite + Walk-Forward")
st.warning("المشروع أكاديمي. التوقعات تقديرية وغير مضمونة وليست نصيحة استثمارية.")

# ============================================================
# الشريط الجانبي
# ============================================================
with st.sidebar:
    st.header("⚙️ إعدادات البيانات")
    symbol = st.selectbox(
        "العملة",
        ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD"])
    interval = st.selectbox("الفاصل الزمني", ["1d", "1h"], index=0)

    if interval == "1d":
        period_options = ["5y", "10y", "max"]
        default_period_idx = 1
    else:
        period_options = ["1mo", "3mo", "6mo", "1y", "2y"]
        default_period_idx = 1

    period = st.selectbox("الفترة التاريخية", period_options, index=default_period_idx)
    st.caption("💡 للدقة يُوصى بـ «max» أو «10y» لليومي (5+ سنوات).")

    horizon = st.slider("أفق التنبؤ (عدد الفترات)", 1, 7, 1)
    test_size = st.slider("نسبة الاختبار", 0.1, 0.3, 0.2, 0.05)

    st.subheader("🎯 ضبط المعاملات الفائقة")
    tune_enabled = st.checkbox(
        "تفعيل GridSearchCV/RandomizedSearchCV لكل خوارزمية", value=True,
        help="الضبط يحدث على مجموعة التدريب فقط عبر TimeSeriesSplit — بلا تسريب.")
    tune_iter = st.slider(
        "عدد التجارب العشوائية (للنماذج ذات الشبكات الكبيرة)", 5, 40, 15)

    st.divider()
    refresh = st.button("🌐 جلب / تحديث البيانات", type="primary", use_container_width=True)
    fetch_full = st.button(
        "📚 جلب أقصى تاريخ متاح (max)",
        use_container_width=True,
        help="يمزج التاريخ الكامل مع البيانات المحفوظة (بلا فقدان).")
    st.divider()
    st.subheader("⚡ تشغيل سريع")
    quick_train_btn = st.button(
        "🚀 جلب 5 سنوات + تدريب تلقائي",
        type = "primary",
        use_container_width = True,
        key = "quick_train_btn",
        help = "خطوة واحدة: جلب 5 سنوات (أو 2 سنة للساعة) + حفظ + ضبط + تدريب كل النماذج."
        )
    st.caption("يستخدم نفس إعدادات الضبط والأفق من الأعلى.")
    
    if st.session_state.get("last_quick_train") :
        info_q = st.session_state["last_quick_train"]
        st.success(
            f"آخر تشغيل: **{info_q['symbol']}** | "
            f"{info_q['rows']:,} صف | الأفضل: **{info_q['best']}**"
            )

# ============================================================
# الأسعار المباشرة
# ============================================================
st.divider()
st.header("💹 أسعار العملات المباشرة حالياً")
st.caption("لقطة أسعار سوقية مجمّعة من CoinGecko — تُخزَّن مؤقتاً 60 ثانية.")

@st.cache_data(ttl=60, show_spinner=False)
def get_cached_live_prices():
    return fetch_live_prices()

# --- أزرار التحكم ---
col_btn, col_opt = st.columns([3, 2])
with col_btn:
    live_refresh = st.button(
        "🔄 تحديث الأسعار المباشرة الآن",
        key="live_refresh_btn",
        use_container_width=True)
with col_opt:
    live_with_save_retrain = st.checkbox(
        "💾 حفظ + إعادة تدريب النموذج",
        key="live_save_retrain_cb",
        value=False,
        help="عند تفعيله مع الضغط على الزر: يجلب أحدث بيانات OHLC من Yahoo، "
             "يحفظها في SQLite، ثم يمسح كاش النماذج ليُعاد تدريبها على البيانات الجديدة.")

# --- معالجة الضغط ---
if live_refresh:
    get_cached_live_prices.clear()

    # الخطوة الإضافية: جلب + حفظ + إعادة تدريب
    if live_with_save_retrain:
        try:
            # فترة قصيرة تكفي للتحديث التدريجي
            fetch_period = "1mo" if interval == "1d" else "1mo"

            with st.spinner(
                f"📥 جلب أحدث بيانات {symbol} ({interval}) من Yahoo..."):
                raw_new = fetch_market_data(symbol, fetch_period, interval)
                clean_new, rep_new = clean_market_data(
                    raw_new, return_report=True)
                changed = upsert_market_data(clean_new, symbol, interval)

            st.session_state["clean_report"] = rep_new

            if changed > 0:
                # امسح كاش النماذج → يُعاد التدريب تلقائياً لاحقاً
                cleared = 0
                for k in list(st.session_state.keys()):
                    if k.startswith("trained_"):
                        del st.session_state[k]
                        cleared += 1

                st.success(
                    f"✅ حُدّث **{changed:,}** سجل جديد في SQLite. "
                    f"مُسح {cleared} كاش — سيُعاد التدريب تلقائياً.")
                st.toast(
                    f"✅ {changed:,} سجل جديد — جاهز لإعادة التدريب",
                    icon="✅")
            else:
                st.info(
                    "ℹ️ لا توجد بيانات جديدة (السوق مغلق أو البيانات محدَّثة). "
                    "النماذج الحالية ستبقى كما هي.")

        except Exception as exc:
            st.error(f"❌ تعذّر جلب بيانات OHLC من Yahoo: {exc}")
            st.info(
                "الأسعار المباشرة (CoinGecko) ستعمل، "
                "لكن النماذج لم تُحدَّث. جرّب لاحقاً أو استخدم "
                "«🌐 جلب / تحديث البيانات» في الشريط الجانبي.")

# --- عرض الأسعار المباشرة (كما هو) ---
try:
    with st.spinner("جلب أحدث الأسعار..."):
        live_prices = get_cached_live_prices()
    if live_prices.empty:
        st.warning("لم يُرجع مصدر الأسعار بيانات حالياً.")
    else:
        dp = live_prices.copy()
        for col in ["السعر (USD)", "أعلى سعر 24 ساعة", "أدنى سعر 24 ساعة"]:
            dp[col] = dp[col].map(lambda x: f"${x:,.6f}" if pd.notna(x) else "—")
        for col in ["حجم التداول 24 ساعة", "القيمة السوقية"]:
            dp[col] = dp[col].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
        dp["التغير 24 ساعة (%)"] = dp["التغير 24 ساعة (%)"].map(
            lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")
        st.dataframe(
            dp.drop(columns=["آخر تحديث للمصدر"]),
            use_container_width=True, hide_index=True)
        if "آخر تحديث للمصدر" in live_prices:
            st.caption("آخر تحديث للمصدر: " +
                       str(live_prices["آخر تحديث للمصدر"].max()))
        st.download_button(
            "⬇️ تنزيل الأسعار الحالية CSV",
            live_prices.to_csv(index=False).encode("utf-8-sig"),
            "live_crypto_prices.csv", "text/csv", key="dl_live")
except Exception as exc:
    st.error(f"تعذر تحميل الأسعار الحالية: {exc}")

st.divider()

# ============================================================
# مزامنة البيانات
# ============================================================
def sync_online_data(symbol, period, interval, full_history=False):
    raw = fetch_max_history(symbol, interval) if full_history \
          else fetch_market_data(symbol, period, interval)
    clean, report = clean_market_data(raw, return_report=True)
    changed = upsert_market_data(clean, symbol, interval)
    saved, _ = clean_market_data(read_market_data(symbol, interval), return_report=True)
    return saved, changed, report

if refresh or fetch_full:
    try:
        with st.spinner("جلب البيانات وحفظها..."):
            saved_df, changed, report = sync_online_data(
                symbol, period, interval, full_history=fetch_full)
        st.session_state["clean_report"] = report
        # إبطال كاش النماذج
        for k in list(st.session_state.keys()):
            if k.startswith("trained_"):
                del st.session_state[k]
        st.success(
            f"اكتملت المزامنة. إجمالي السجلات: {len(saved_df):,} | "
            f"عمليات الإدراج/التحديث: {changed:,}.")
    except Exception as exc:
        st.error(f"تعذر جلب البيانات: {exc}")


# ============================================================
# زر جلب 5 سنوات + تدريب تلقائي
# ============================================================
if quick_train_btn:
    # تحديد الفترة (ساعة = 2 سنة كحد أقصى من Yahoo)
    if interval == "1d":
        fetch_period = "5y"
    else:
        fetch_period = "2y"
        st.info("ℹ️ بيانات الساعة محدودة بـ 730 يوماً (سنتان) من Yahoo Finance.")

    pipe = st.progress(0.0, text="بدء التشغيل...")
    status_box = st.empty()

    # --- الخطوة 1: جلب البيانات ---
    pipe.progress(0.10, text=f"🌐 جلب {fetch_period} من {symbol}...")
    try:
        raw_q = fetch_market_data(symbol, fetch_period, interval)
        clean_q, report_q = clean_market_data(raw_q, return_report=True)
        st.session_state["clean_report"] = report_q
        pipe.progress(0.20, text=f"✅ جُلب {len(clean_q):,} صف.")
    except Exception as exc:
        pipe.empty()
        status_box.empty()
        st.error(f"❌ فشل الجلب: {exc}")
        st.stop()

    # --- الخطوة 2: الحفظ في SQLite ---
    pipe.progress(0.25, text="💾 حفظ في قاعدة البيانات...")
    try:
        changed_q = upsert_market_data(clean_q, symbol, interval)
        pipe.progress(0.30, text=f"✅ حُفظ/حُدّث {changed_q:,} سجل.")
    except Exception as exc:
        pipe.empty()
        status_box.empty()
        st.error(f"❌ فشل الحفظ: {exc}")
        st.stop()

    # --- الخطوة 3: إعادة تحميل البيانات المحفوظة ---
    pipe.progress(0.35, text="🔄 إعادة تحميل من SQLite...")
    try:
        df_q = clean_market_data(read_market_data(symbol, interval))
        if len(df_q) < 180:
            raise ValueError(f"عدد الصفوف {len(df_q)} أقل من الحد الأدنى (180).")
        pipe.progress(0.40, text=f"✅ {len(df_q):,} صف جاهز للتدريب.")
    except Exception as exc:
        pipe.empty()
        status_box.empty()
        st.error(f"❌ فشل التحميل: {exc}")
        st.stop()

    # --- الخطوة 4: بناء الخصائص ---
    pipe.progress(0.45, text="🔧 بناء الخصائص الفنية...")
    try:
        supervised_q = make_supervised_dataset(df_q, horizon=horizon)
        latest_x_q = make_latest_features(df_q)
        pipe.progress(0.50, text=f"✅ {len(supervised_q):,} صف تدريب بعد الخصائص.")
    except Exception as exc:
        pipe.empty()
        status_box.empty()
        st.error(f"❌ فشل بناء الخصائص: {exc}")
        st.stop()

    # --- الخطوة 5: التدريب والضبط ---
    pipe.progress(0.50, text="🤖 تدريب وضبط النماذج...")

    def _prog_quick(i, n, name):
        pct = 0.50 + 0.45 * (i / max(n, 1))
        pipe.progress(min(pct, 0.95),
                      text=f"🤖 ({i}/{n}) {name} — "
                           f"{'ضبط + تدريب' if tune_enabled else 'تدريب'}")

    try:
        results_q, preds_q, fitted_q, best_q, tuning_q = evaluate_models_tuned(
            supervised_q, test_size=test_size,
            tune=tune_enabled, n_iter=tune_iter,
            on_progress=_prog_quick)
    except Exception as exc:
        pipe.empty()
        status_box.empty()
        st.error(f"❌ فشل التدريب: {exc}")
        st.stop()

    pipe.progress(1.0, text="✅ اكتمل التشغيل بنجاح.")

    # --- الخطوة 6: حفظ النتائج في الكاش (نفس مفتاح التطبيق الرئيسي) ---
    cache_key_q = (
        f"trained_{symbol}_{interval}_{horizon}_"
        f"{len(supervised_q)}_"
        f"{str(pd.Timestamp(supervised_q['Date'].iloc[-1]))}_"
        f"tune{int(tune_enabled)}_{tune_iter}"
    )
    st.session_state[cache_key_q] = (
        results_q, preds_q, fitted_q, best_q, tuning_q)

    st.session_state["last_quick_train"] = {
        "symbol": symbol,
        "rows": len(df_q),
        "best": best_q,
        "time": pd.Timestamp.now(),
    }
    st.session_state["active_symbol"] = symbol
    st.session_state["active_interval"] = interval

    # ملخص سريع
    best_row_q = results_q[results_q["Model"] == best_q].iloc[0]
    status_box.success(
        f"✅ **اكتمل التشغيل:** {len(df_q):,} صف | "
        f"أفضل نموذج: **{best_q}** | "
        f"RMSE: {best_row_q['RMSE']:,.2f} | "
        f"MAPE: {best_row_q['MAPE_%']:.2f}% | "
        f"R²: {best_row_q['R2']:.3f}")

    pipe.empty()
    # نكمل التنفيذ عاديًا — الكود التالي سيستخدم الكاش تلقائياً
    
# ============================================================
# تحميل البيانات من SQLite
# ============================================================
try:
    df = read_market_data(symbol, interval)
except Exception:
    df = pd.DataFrame()

if df.empty:
    st.info("لا توجد بيانات محفوظة. اضغط «جلب / تحديث البيانات» للبدء.")
    st.markdown(f"**قاعدة البيانات:** `{DB_PATH}`")
    st.dataframe(get_storage_stats(), use_container_width=True)
    st.stop()

try:
    df = clean_market_data(df)
except Exception as exc:
    st.error(f"فشل تنظيف البيانات المحفوظة: {exc}")
    st.stop()

if len(df) < 180:
    st.warning(f"عدد السجلات {len(df)} فقط — يُنصح بـ 180+ قبل تدريب النماذج.")
    st.stop()

# ============================================================
# بناء الخصائص
# ============================================================
try:
    supervised = make_supervised_dataset(df, horizon=horizon)
    latest_x = make_latest_features(df)
except Exception as exc:
    st.exception(exc)
    st.stop()

# ============================================================
# كاش التدريب
# ============================================================
cache_key = (
    f"trained_{symbol}_{interval}_{horizon}_"
    f"{len(supervised)}_"
    f"{str(pd.Timestamp(supervised['Date'].iloc[-1]))}_"
    f"tune{int(tune_enabled)}_{tune_iter}"
)

if cache_key in st.session_state:
    results, predictions, fitted_models, best_name, tuning_df = \
        st.session_state[cache_key]
    st.caption("♻️ تم تحميل النماذج من الكاش (بلا إعادة تدريب).")
else:
    progress = st.progress(0.0, text="بدء التدريب...")
    status = st.empty()

    def _on_progress(i, n, name):
        progress.progress(min(i / n, 1.0), text=f"({i}/{n}) {name}")
        status.info(f"🔧 {name}")

    try:
        with st.spinner("تدريب وضبط النماذج (قد يستغرق دقيقة أو دقيقتين)..."):
            results, predictions, fitted_models, best_name, tuning_df = \
                evaluate_models_tuned(
                    supervised, test_size=test_size,
                    tune=tune_enabled, n_iter=tune_iter,
                    on_progress=_on_progress)
        progress.empty()
        status.empty()
        st.session_state[cache_key] = (
            results, predictions, fitted_models, best_name, tuning_df)
        st.success(f"اكتمل التدريب. أفضل نموذج: **{best_name}**")
    except Exception as exc:
        progress.empty()
        status.empty()
        st.exception(exc)
        st.stop()

# ============================================================
# التوقع الحالي (للمؤشرات العلوية)
# ============================================================
try:
    best_model_refit = fit_best_model(fitted_models[best_name], supervised)
    forecast = forecast_price(best_model_refit, latest_x)
except Exception as exc:
    st.warning(f"تعذر حساب التوقع الحالي: {exc}")
    forecast = float(df["Close"].iloc[-1])

# ============================================================
# المؤشرات العلوية
# ============================================================
span = get_data_span(symbol, interval)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("آخر سعر إغلاق", f"{df.Close.iloc[-1]:,.4f}")
c2.metric("السعر المتوقع (أفضل نموذج)", f"{forecast:,.4f}",
          f"{(forecast/df.Close.iloc[-1]-1)*100:+.2f}%")
c3.metric("أفضل نموذج", best_name)
c4.metric("عدد السجلات", f"{len(df):,}")
if span:
    c5.metric("سنوات البيانات", f"{span['years']:.1f} سنة")
else:
    c5.metric("سنوات البيانات", "—")

if span and span["years"] < 3:
    st.warning(
        f"⚠️ لديك {span['years']:.1f} سنة فقط. للتنبؤ الدقيق يُوصى بـ 5+ سنوات. "
        "اضغط «📚 جلب أقصى تاريخ متاح» في الشريط الجانبي.")

st.caption(
    f"العملة: {symbol} | الفاصل: {interval} | الأفق: {horizon} | "
    f"DB: `{DB_PATH.name}`")

# ============================================================
# التبويبات
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 نظرة عامة",
    "🧹 تقرير التنظيف",
    "🤖 مقارنة النماذج",
    "📈 Walk-Forward Validation",
    "🎯 التنبؤ (اختيار الخوارزمية)",
    "🔮 التنبؤ بتاريخ مستقبلي",
    "🔍 أهمية الخصائص",
    "🗄️ قاعدة البيانات",
])

# ---------------- tab1: نظرة عامة ----------------
with tab1:
    st.subheader("السعر التاريخي من قاعدة البيانات")
    st.plotly_chart(make_price_chart(df), use_container_width=True)
    st.subheader("إحصاءات وصفية")
    st.dataframe(
        df[["Open", "High", "Low", "Close", "Volume"]].describe().T,
        use_container_width=True)

# ---------------- tab2: تقرير التنظيف ----------------
with tab2:
    st.subheader("🧹 تقرير تنظيف البيانات")
    report = st.session_state.get("clean_report")
    if not report:
        st.info("سيظهر التقرير بعد أول جلب/تحديث للبيانات.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("الصفوف الأصلية", f"{report['original_rows']:,}")
        m2.metric("الصفوف النهائية", f"{report['final_rows']:,}")
        m3.metric("نسبة الحذف", f"{report['drop_pct']:.2f}%")

        st.markdown("**الخطوات المُنفَّذة:**")
        steps_df = pd.DataFrame(report["steps"],
                                columns=["الخطوة", "عدد المحذوف"])
        st.dataframe(steps_df, use_container_width=True, hide_index=True)

        if report["warnings"]:
            st.markdown("**تحذيرات جودة البيانات:**")
            for w in report["warnings"]:
                st.warning(w)
        else:
            st.success("لا توجد تحذيرات جودة.")
        st.info("لا يُحذف أي سعر شاذ آلياً — التحركات الحادة قد تكون حقيقية.")

# ---------------- tab3: مقارنة النماذج ----------------
with tab3:
    st.subheader("مقارنة الأداء (TimeSeriesSplit للضبط + Holdout للاختبار)")
    st.plotly_chart(make_model_chart(results), use_container_width=True)
    st.dataframe(
        results.style.format({
            "MAE": "{:,.5f}", "RMSE": "{:,.5f}",
            "MAPE_%": "{:.2f}%", "R2": "{:.4f}"}),
        use_container_width=True)

    st.subheader("🎛️ تفاصيل الضبط لكل نموذج")
    st.dataframe(
        tuning_df.style.format({"Best CV RMSE": "{:,.5f}"}),
        use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🧪 مقارنة عبر TimeSeriesSplit CV (على المعاملات الافتراضية)")
    st.caption("مفيد لمقارنة «الأداء الافتراضي» مقابل «الأداء بعد الضبط».")
    if st.button("▶️ تشغيل TimeSeriesSplit CV (3 طيّات)", key="run_cv"):
        try:
            with st.spinner("تشغيل CV..."):
                cv_results = evaluate_models_cv(supervised, n_splits=3)
            st.session_state["cv_results"] = cv_results
        except Exception as exc:
            st.error(f"فشل CV: {exc}")
    cv_results = st.session_state.get("cv_results")
    if cv_results is not None:
        st.dataframe(
            cv_results.style.format({
                "MAE": "{:,.5f}", "RMSE": "{:,.5f}", "RMSE_std": "{:,.5f}",
                "MAPE_%": "{:.2f}%", "R2": "{:.4f}"}),
            use_container_width=True)

    st.divider()
    st.subheader("📚 معلومات الخوارزميات (مكان كل نموذج في الكود)")
    grouped = get_models_by_family()
    info_cols = st.columns(2)
    for i, fam in enumerate(MODEL_FAMILIES):
        with info_cols[i % 2]:
            with st.expander(f"🏷️ عائلة: {fam}"):
                for mname in grouped[fam]:
                    info = MODEL_INFO[mname]
                    st.markdown(f"**{mname}** — {info['desc']}")
                    st.code(
                        f"Hyperparams: {info['hyperparams']}\n"
                        f"Location: {info['where']}", language="text")

    st.divider()
    st.subheader("📋 شبكات المعاملات المتاحة للضبط")
    for name, grid in TUNING_GRIDS.items():
        if grid:
            with st.expander(f"{name} — {len(grid)} معامل"):
                st.json(grid)
        else:
            st.caption(f"**{name}:** لا توجد معاملات قابلة للضبط")

# ---------------- tab4: Walk-Forward Validation ----------------
with tab4:
    st.subheader("📈 Walk-Forward Validation — تحقق متدرج زمني")
    st.caption(
        "يحاكي التداول: تدريب على نافذة، اختبار على التالية، تحريك النافذة، تكرار. "
        "أصدق من holdout واحد لقياس الاستقرار عبر الزمن.")

    stored_h = st.session_state.get("wfv_horizon")
    if stored_h and stored_h != horizon:
        st.warning(f"نتائج WFV محسوبة على أفق {stored_h}، والأفق الحالي {horizon}. أعد التشغيل.")

    c1, c2, c3 = st.columns(3)
    with c1:
        wfv_initial_frac = st.slider("نسبة التدريب الأولية", 0.3, 0.8, 0.6, 0.05,
                                     key="wfv_init")
    with c2:
        wfv_max_folds = st.slider("عدد الطيّات الأقصى", 5, 60, 20, 1,
                                  key="wfv_folds")
    with c3:
        wfv_window_mode = st.selectbox(
            "نمط نافذة التدريب",
            ["متوسعة (Expanding)", "متدرجة (Rolling)"],
            key="wfv_mode")

    c4, c5 = st.columns(2)
    with c4:
        wfv_tune_initial = st.checkbox(
            "ضبط المعاملات مرة واحدة على التدريب الأولي",
            value=True, key="wfv_tune_init",
            help="الضبط على نافذة التدريب الأولى فقط — لا تسريب.")
    with c5:
        wfv_test_window = st.number_input(
            "حجم الاختبار لكل طيّة", 1, 10, 1, 1, key="wfv_tw")

    wfv_models = st.multiselect(
        "النماذج المراد اختبارها (قلّل العدد لتسريع WFV)",
        options=results["Model"].tolist(),
        default=results["Model"].head(5).tolist(),
        key="wfv_models")

    if not wfv_models:
        st.warning("اختر نموذجاً واحداً على الأقل.")

    run_wfv = st.button(
        "▶️ تشغيل Walk-Forward Validation", type="primary",
        use_container_width=True, disabled=not wfv_models)

    if run_wfv:
        progress = st.progress(0.0, text="بدء WFV...")
        status = st.empty()

        def _prog(i, n, label):
            progress.progress(min(i / n, 1.0), text=f"({i}/{n}) {label}")
            status.info(f"📊 {label}")

        try:
            with st.spinner("تشغيل الطيّات..."):
                per_fold, summary = walk_forward_all_models(
                    supervised,
                    initial_train_frac=wfv_initial_frac,
                    n_max_folds=wfv_max_folds,
                    test_window=wfv_test_window,
                    expanding=wfv_window_mode.startswith("متوسعة"),
                    tune_initial=wfv_tune_initial,
                    tune_iters=tune_iter,
                    models_filter=wfv_models,
                    on_progress=_prog)
            st.session_state["wfv_per_fold"] = per_fold
            st.session_state["wfv_summary"] = summary
            st.session_state["wfv_horizon"] = horizon
            progress.empty()
            status.empty()
            st.success("اكتملت WFV.")
        except Exception as exc:
            progress.empty()
            status.empty()
            st.exception(exc)

    per_fold = st.session_state.get("wfv_per_fold")
    summary = st.session_state.get("wfv_summary")

    if per_fold is None or summary is None:
        st.info("اضغط «تشغيل» لعرض النتائج.")
    else:
        st.divider()
        st.subheader("📊 ملخص الأداء عبر كل الطيّات")
        st.dataframe(
            summary.drop(columns=["Fold_step"], errors="ignore").style.format({
                "MAE_mean": "{:,.5f}", "MAE_std": "{:,.5f}",
                "RMSE_mean": "{:,.5f}", "RMSE_std": "{:,.5f}",
                "MAPE_mean": "{:.2f}%", "MAPE_std": "{:.2f}%",
                "R2_mean": "{:.4f}", "R2_std": "{:.4f}"}),
            use_container_width=True, hide_index=True)

        st.plotly_chart(make_wfv_summary_chart(summary), use_container_width=True)

        rec = recommend_models_from_wfv(summary)
        if rec:
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("🏆 أفضل متوسط RMSE", rec["best_mean_rmse"])
            rc2.metric("🎯 الأكثر استقراراً", rec["most_stable"])
            rc3.metric("🛡️ أفضل أسوأ حالة (95%)", rec["best_worst_case"])

        st.divider()
        st.subheader("📉 تطور RMSE عبر الزمن")
        st.plotly_chart(
            make_wfv_fold_rmse_chart(per_fold, models=wfv_models),
            use_container_width=True)

        st.divider()
        st.subheader("🎯 Actual vs Predicted — على امتداد الطيّات")
        wfv_choice = st.selectbox(
            "النموذج", options=summary["Model"].tolist(), index=0)
        st.plotly_chart(
            make_wfv_actual_vs_pred_chart(per_fold, wfv_choice),
            use_container_width=True)

        st.subheader("📋 تفاصيل كل طيّة")
        st.dataframe(
            per_fold[per_fold["Model"] == wfv_choice].style.format({
                "MAE": "{:,.5f}", "RMSE": "{:,.5f}",
                "MAPE_%": "{:.2f}%", "R2": "{:.4f}",
                "Actual": "{:,.4f}", "Predicted": "{:,.4f}"}),
            use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ WFV — تفاصيل الطيّات CSV",
            per_fold.to_csv(index=False).encode("utf-8"),
            "wfv_per_fold.csv", "text/csv", key="dl_wfv_folds")
        st.download_button(
            "⬇️ WFV — الملخص CSV",
            summary.to_csv(index=False).encode("utf-8"),
            "wfv_summary.csv", "text/csv", key="dl_wfv_summary")

        st.divider()
        st.subheader("🎯 دقة الإشارة (الهامش + الاتجاه)")
        tol = st.slider("هامش الخطأ المسموح (%)", 0.5, 15.0, 3.0, 0.5,
                        key="wfv_tol")
        acc = wfv_signal_accuracy(per_fold, tolerance_pct=tol)
        st.dataframe(
            acc.style.format({
                "within_tolerance_pct": "{:.1f}%",
                "median_error_pct": "{:.2f}%",
                "p95_error_pct": "{:.2f}%",
                "direction_accuracy_pct": "{:.1f}%"}),
            use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🔗 حفظ نموذج WFV كخيار افتراضي للتنبؤ المستقبلي")
        options_pref = list(dict.fromkeys(
            [rec["best_mean_rmse"], rec["most_stable"], rec["best_worst_case"]]
            + summary["Model"].tolist()))
        pref_choice = st.selectbox("اختر النموذج المفضل", options=options_pref)
        pc1, pc2 = st.columns(2)
        with pc1:
            if st.button("💾 حفظ كخيار افتراضي", key="wfv_save"):
                st.session_state["preferred_model"] = pref_choice
                st.success(f"تم حفظ **{pref_choice}**.")
        with pc2:
            if st.button("🗑️ حذف التفضيل", key="wfv_clear"):
                st.session_state.pop("preferred_model", None)
                st.info("تم الحذف.")

# ---------------- tab5: التنبؤ (اختيار الخوارزمية) ----------------
with tab5:
    st.subheader("🎯 اختر الخوارزمية للتنبؤ والرسم")
    st.caption("القائمة الأولى هي الأفضل تلقائياً (RMSE أقل).")

    forecast_model_choice = st.selectbox(
        "النموذج المستخدم للتنبؤ والرسم",
        options=results["Model"].tolist(),
        index=0,
        help="سيُعاد تدريب هذا النموذج على كامل البيانات للتنبؤ النهائي.")

    try:
        chosen_refit = fit_best_model(fitted_models[forecast_model_choice], supervised)
        selected_forecast = forecast_price(chosen_refit, latest_x)
    except Exception as exc:
        st.error(f"تعذر التنبؤ: {exc}")
        st.stop()

    sel_row = results[results["Model"] == forecast_model_choice].iloc[0]
    sel_info = MODEL_INFO.get(forecast_model_choice, {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("السعر المتوقع", f"{selected_forecast:,.4f}",
              f"{(selected_forecast/df.Close.iloc[-1]-1)*100:+.2f}%")
    m2.metric("RMSE", f"{sel_row['RMSE']:,.4f}")
    m3.metric("MAPE", f"{sel_row['MAPE_%']:.2f}%")
    m4.metric("R²", f"{sel_row['R2']:.4f}")

    st.info(
        f"**العائلة:** {sel_info.get('family','—')} | "
        f"**الوصف:** {sel_info.get('desc','—')}  \n"
        f"**Hyperparameters:** `{sel_info.get('hyperparams','—')}`  \n"
        f"**موقع التعديل:** `{sel_info.get('where','—')}`")

    st.plotly_chart(
        make_prediction_chart(predictions, forecast_model_choice),
        use_container_width=True)

    st.subheader("🔬 مقارنة تنبؤات عدة نماذج على فترة الاختبار")
    multi = st.multiselect(
        "اختر النماذج",
        options=results["Model"].tolist(),
        default=results["Model"].head(3).tolist(),
        key="multi_models")
    if multi:
        st.plotly_chart(
            make_multi_model_forecast_chart(predictions, multi),
            use_container_width=True)

# ---------------- tab6: التنبؤ بتاريخ مستقبلي ----------------
with tab6:
    st.subheader("🔮 التنبؤ بسعر في تاريخ مستقبلي تحدده أنت")
    st.caption(
        "يعيد تدريب النماذج على الأفق المناسب تلقائياً لضمان الدقة، "
        "ثم يتنبأ باستخدام خصائص آخر نقطة معروفة.")

    last_date = pd.to_datetime(df["Date"].iloc[-1], utc=True)

    if interval == "1d":
        default_offset = pd.Timedelta(days=7)
        max_offset = pd.Timedelta(days=60)
        min_offset = pd.Timedelta(days=1)
    else:
        default_offset = pd.Timedelta(hours=24)
        max_offset = pd.Timedelta(hours=60)
        min_offset = pd.Timedelta(hours=1)

    max_date = (last_date + max_offset).date()
    min_date = (last_date + min_offset).date()
    default_date = (last_date + default_offset).date()
    if default_date > max_date:
        default_date = max_date
    if default_date < min_date:
        default_date = min_date

    col_a, col_b = st.columns([1, 2])
    with col_a:
        date_only = st.date_input(
            "التاريخ المستقبلي",
            value=default_date,
            min_value=min_date,
            max_value=max_date,
            key="future_date_pick")
        
    # 🆕 عرض حالة السوق الحالية
    try :
        regime = detect_current_regime(df)
        if regime :
            if regime["is_high_volatility"] :
                st.error(
                    f"🌪️ **حالة السوق: {regime['current_regime']}** — "
                    f"التقلب الحالي {regime['current_volatility'] * 100:.2f}% "
                    f"(متوسط {regime['avg_volatility'] * 100:.2f}%). "
                    f"{regime['recommendation']}"
                    )
            else :
                st.success(
                    f"✅ **حالة السوق: {regime['current_regime']}** — "
                    f"التقلب {regime['current_volatility'] * 100:.2f}%. "
                    f"{regime['recommendation']}"
                    )
    except Exception as e :
        st.caption(f"تعذر تحليل حالة السوق: {e}")
    
    with col_b:
        pref = st.session_state.get("preferred_model")
        model_list = results["Model"].tolist()
        default_idx = model_list.index(pref) if pref in model_list else 0
        chosen_model = st.selectbox(
            "النموذج",
            options=model_list,
            index=default_idx,
            key="future_model_pick",
            help=("النموذج المفضل المحفوظ من WFV."
                  if pref in model_list
                  else "القائمة الأولى = الأفضل (RMSE أقل)."))

    try:
        provisional = compute_horizon(df, date_only, interval)
        st.info(f"**الأفق المحسوب:** {provisional} فترة من "
                f"`{last_date.date()}` حتى `{date_only}`.")
    except Exception as e:
        st.error(str(e))
        st.stop()

    if provisional > 14:
        st.warning(f"⚠️ الأفق {provisional} فترة قد يُنتج خطأً واسعاً. "
                   "فسّر النتيجة بحذر.")

    use_tune_here = st.checkbox(
        "🎯 ضبط المعاملات لهذا الأفق (أبطأ لكن أدق)",
        value=True, key="future_tune")

    if st.button("🚀 تنبؤ بالتاريخ المحدد", type="primary",
                 use_container_width=True, key="future_run"):
        try:
            with st.spinner(f"ضبط وتدريب على أفق {provisional}..."):
                result = predict_at_date(
                    df, date_only, interval, chosen_model,
                    tune=use_tune_here, n_iter=tune_iter)
            st.session_state["future_result"] = result
            st.session_state["future_all_models"] = None
        except Exception as e:
            st.exception(e)

    fr = st.session_state.get("future_result")
    if fr:
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("السعر المتوقع", f"{fr['prediction']:,.4f}",
                  f"{(fr['prediction']/fr['last_price']-1)*100:+.2f}%")
        m2.metric("آخر سعر معروف", f"{fr['last_price']:,.4f}",
                  f"({fr['last_date'].date()})")
        m3.metric("الأفق", f"{fr['horizon']} فترة")
        m4.metric("التاريخ المستهدف", str(fr["target_date"].date()))

        st.info(
            f"**النموذج:** {fr['model']} — {fr['family']}  \n"
            f"**الوصف:** {fr['description']}  \n"
            f"**Hyperparameters:** `{fr['hyperparams']}`  \n"
            f"**موقع التعديل:** `{fr['where_to_edit']}`  \n"
            f"**مقاييس الأفق ({fr['horizon']}):** "
            f"RMSE={fr['rmse']:.4f} | MAPE={fr['mape']:.2f}% | R²={fr['r2']:.4f}")

        st.plotly_chart(
            make_future_forecast_chart(
                df, fr["target_date"], fr["prediction"],
                fr["model"], fr["mape"], fr["last_date"]),
            use_container_width=True)

        st.subheader("📌 الخصائص السابقة المستخدمة في التنبؤ")
        st.caption(f"القيم مأخوذة من الصف الأخير (`{fr['last_date']}`).")
        feat_row = fr["latest_features"].T.reset_index()
        feat_row.columns = ["الخاصية", "القيمة"]
        st.dataframe(
            feat_row.style.format({"القيمة": "{:,.6f}"}),
            use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ الخصائص المستخدمة CSV",
            feat_row.to_csv(index=False).encode("utf-8"),
            f"features_{symbol}_{fr['target_date'].date()}.csv",
            "text/csv", key="dl_future_features")

        st.subheader("🎛️ تفاصيل ضبط المعاملات لهذا الأفق")
        st.dataframe(
            fr["tuning_df"].style.format({"Best CV RMSE": "{:,.5f}"}),
            use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🔬 ماذا يتوقع كل نموذج لنفس التاريخ؟")
        if st.button("احسب توقعات كل النماذج", key="future_all_btn"):
            try:
                with st.spinner("تدريب النماذج ومقارنة التوقعات..."):
                    all_df = predict_all_models_at_date(
                        df, date_only, interval,
                        tune=use_tune_here, n_iter=tune_iter)
                st.session_state["future_all_models"] = all_df
            except Exception as e:
                st.exception(e)

        all_df = st.session_state.get("future_all_models")
        if all_df is not None:
            st.plotly_chart(
                make_horizon_comparison_chart(all_df),
                use_container_width=True)
            st.dataframe(
                all_df.style.format({
                    "Prediction": "{:,.4f}", "Change_%": "{:+.2f}%",
                    "RMSE": "{:,.5f}", "MAPE_%": "{:.2f}%",
                    "R2": "{:.4f}"}),
                use_container_width=True, hide_index=True)

# ---------------- tab7: أهمية الخصائص ----------------
with tab7:
    st.subheader("🔍 أهمية الخصائص")
    st.caption("تُستخرج من feature_importances_ أو coef_. "
               "بعض النماذج (KNN، SVR) لا تدعم ذلك.")

    fi_model = st.selectbox(
        "اختر النموذج",
        options=results["Model"].tolist(),
        index=0,
        key="fi_model")
    feature_names = [c for c in supervised.columns
                     if c not in ("Date", "target")]
    imp = get_feature_importance(fitted_models[fi_model], feature_names)
    if imp is None:
        st.warning(f"**{fi_model}** لا يدعم استخراج أهمية الخصائص. "
                   "جرّب Random Forest، Gradient Boosting، Decision Tree، "
                   "أو Linear/Ridge/Lasso.")
    else:
        st.plotly_chart(
            make_feature_importance_chart(imp, fi_model),
            use_container_width=True)
        st.dataframe(
            imp.style.format({
                "Importance": "{:.6f}",
                "Importance_%": "{:.2f}%"}),
            use_container_width=True, hide_index=True)

# ---------------- tab8: قاعدة البيانات ----------------
with tab8:
    st.subheader("حالة التخزين الدائم")
    st.write(f"قاعدة البيانات: `{DB_PATH}`")
    if span:
        st.caption(
            f"النطاق: {span['start'].date()} → {span['end'].date()} "
            f"({span['years']:.1f} سنة، {span['rows']:,} سجل).")
    st.dataframe(get_storage_stats(), use_container_width=True)

    st.subheader("آخر السجلات المحفوظة")
    st.dataframe(df.tail(100), use_container_width=True)

    st.subheader("⬇️ تنزيلات")
    st.download_button(
        "⬇️ البيانات المحفوظة CSV",
        df.to_csv(index=False).encode("utf-8"),
        f"{symbol}_{interval}_history.csv", "text/csv",
        key="dl_history")
    st.download_button(
        "⬇️ مقارنة النماذج CSV",
        results.to_csv(index=False).encode("utf-8"),
        "model_comparison.csv", "text/csv", key="dl_models")
    st.download_button(
        "⬇️ تنبؤات الاختبار CSV",
        predictions.to_csv(index=False).encode("utf-8"),
        "test_predictions.csv", "text/csv", key="dl_preds")
    st.download_button(
        "⬇️ تفاصيل الضبط CSV",
        tuning_df.to_csv(index=False).encode("utf-8"),
        "tuning_details.csv", "text/csv", key="dl_tuning")