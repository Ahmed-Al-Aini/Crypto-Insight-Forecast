import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def make_price_chart(df):
    return px.line(df, x="Date", y="Close", title="السعر التاريخي للإغلاق")

def make_model_chart(results):
    fig = px.bar(results.sort_values("RMSE"), x="Model", y="RMSE",
                 color="Family", title="مقارنة النماذج (RMSE أقل = أفضل)")
    fig.update_layout(xaxis_tickangle=-35)
    return fig

def make_prediction_chart(predictions, model_name):
    p = predictions[predictions["Model"] == model_name]
    long = p.melt(id_vars=["Date"], value_vars=["Actual", "Predicted"],
                  var_name="Series", value_name="Price")
    return px.line(long, x="Date", y="Price", color="Series",
                   title=f"الفعلي مقابل المتوقع — {model_name}")

def make_multi_model_forecast_chart(predictions, model_names):
    p = predictions[predictions["Model"].isin(model_names)]
    long = p.melt(id_vars=["Date", "Model"], value_vars=["Actual", "Predicted"],
                  var_name="Series", value_name="Price")
    fig = px.line(long, x="Date", y="Price", color="Model", line_dash="Series",
                  title="مقارنة تنبؤات عدة نماذج على نفس فترة الاختبار")
    return fig

def make_feature_importance_chart(importance_df, model_name):
    top = importance_df.head(20)
    return px.bar(top.sort_values("Importance"),
                  x="Importance", y="Feature", orientation="h",
                  title=f"أهمية الخصائص — {model_name}")

import plotly.graph_objects as go

def make_future_forecast_chart(df, target_date, predicted_price,
                                model_name, error_pct, last_date):
    """
    رسم السعر التاريخي + آخر نقطة + نقطة التنبؤ مع نطاق خطأ ±MAPE%.
    """
    fig = go.Figure()

    # 1) السعر التاريخي
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        name="السعر الفعلي", line=dict(color="#1f77b4", width=1.5)))

    # 2) آخر نقطة معروفة
    fig.add_trace(go.Scatter(
        x=[last_date], y=[df["Close"].iloc[-1]], mode="markers",
        name="آخر سعر معروف",
        marker=dict(size=12, color="black", symbol="circle")))

    # 3) نقطة التنبؤ
    fig.add_trace(go.Scatter(
        x=[target_date], y=[predicted_price], mode="markers+text",
        text=[f"{predicted_price:,.4f}"], textposition="top center",
        name=f"تنبؤ ({model_name})",
        marker=dict(size=18, color="red", symbol="star")))

    # 4) نطاق الخطأ ±error_pct
    if error_pct and error_pct > 0:
        upper = predicted_price * (1 + error_pct / 100)
        lower = predicted_price * (1 - error_pct / 100)
        fig.add_trace(go.Scatter(
            x=[target_date, target_date], y=[lower, upper],
            mode="lines",
            name=f"±{error_pct:.1f}% (MAPE)",
            line=dict(color="red", dash="dot", width=2)))
        fig.add_trace(go.Scatter(
            x=[target_date], y=[upper], mode="markers",
            marker=dict(size=8, color="red", symbol="triangle-up"),
            showlegend=False))
        fig.add_trace(go.Scatter(
            x=[target_date], y=[lower], mode="markers",
            marker=dict(size=8, color="red", symbol="triangle-down"),
            showlegend=False))

    fig.update_layout(
        title=" التنبؤ بسعر مستقبلي",
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified", legend=dict(orientation="h"))
    return fig


def make_horizon_comparison_chart(all_models_df):
    """مقارنة تنبؤ كل النماذج على نفس التاريخ المستقبلي."""
    import plotly.express as px
    return px.bar(
        all_models_df.sort_values("Prediction"),
        x="Prediction", y="Model", orientation="h",
        color="Family", text="Prediction",
        title="تنبؤ كل النموذج لنفس التاريخ المستقبلي")

def run_clustering(df):
    d = df.copy()
    d["daily_return"] = d["Close"].pct_change()
    d["rolling_volatility"] = d["daily_return"].rolling(14).std()
    d["log_volume"] = np.log1p(d["Volume"].clip(lower=0))
    features = d[["daily_return", "rolling_volatility", "log_volume"]] \
        .replace([np.inf, -np.inf], np.nan).dropna()
    if len(features) < 30:
        raise ValueError("لا توجد بيانات كافية للتجميع.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(scaled)
    clustered = d.loc[features.index].copy()
    clustered["Cluster"] = labels.astype(str)
    chart = px.scatter(clustered, x="daily_return", y="rolling_volatility",
                       color="Cluster", size="log_volume",
                       title="حالات السوق (K-Means)")
    summary = clustered.groupby("Cluster").agg(
        observations=("Close", "size"),
        mean_return=("daily_return", "mean"),
        mean_volatility=("rolling_volatility", "mean"),
        mean_close=("Close", "mean"),
    ).reset_index()
    return {"chart": chart, "summary": summary}


def make_wfv_fold_rmse_chart(per_fold, models=None):
    """تطور RMSE لكل طيّة عبر الزمن — يكشف انهيار الاستقرار."""
    df = per_fold.copy()
    if models:
        df = df[df["Model"].isin(models)]
    df = df.sort_values("Test start")
    fig = px.line(
        df, x="Test start", y="RMSE", color="Model",
        markers=True,
        title="تطور RMSE عبر طيّات WFV (الأقل والأكثر استقراراً = أفضل)")
    fig.update_layout(xaxis_title="تاريخ بداية كل طيّة", yaxis_title="RMSE")
    return fig


def make_wfv_actual_vs_pred_chart(per_fold, model_name):
    """فعلي vs متوقع على امتداد كل الطيّات لنموذج واحد."""
    import plotly.graph_objects as go
    df = per_fold[per_fold["Model"] == model_name].sort_values("Test start")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Test start"], y=df["Actual"], mode="lines+markers",
        name="Actual", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(
        x=df["Test start"], y=df["Predicted"], mode="lines+markers",
        name="Predicted", line=dict(color="#d62728")))
    fig.update_layout(
        title=f"Walk-Forward: الفعلي مقابل المتوقع — {model_name}",
        xaxis_title="تاريخ بداية الطيّة", yaxis_title="Price",
        hovermode="x unified")
    return fig


def make_wfv_summary_chart(summary):
    """شريط متوسط RMSE ± Std لكل نموذج."""
    import plotly.graph_objects as go
    df = summary.sort_values("RMSE_mean")
    fig = go.Figure(go.Bar(
        x=df["Model"], y=df["RMSE_mean"],
        error_y=dict(type="data", array=df["RMSE_std"].fillna(0).tolist()),
        # marker_color=df["Family"],
        text=df["RMSE_mean"].map(lambda v: f"{v:,.4f}"),
        textposition="outside"))
    fig.update_layout(
        title="WFV — متوسط RMSE ± الانحراف المعياري",
        xaxis_tickangle=-35, yaxis_title="RMSE")
    return fig

def detect_current_regime(df):
    """
    يحدد حالة السوق الحالية (هادئ/متوسط/متقلب).
    يستخدم K-Means المدرب على العوائد والتقلب والحجم.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    d = df.copy()
    d["daily_return"] = d["Close"].pct_change()
    d["rolling_volatility"] = d["daily_return"].rolling(14).std()
    d["log_volume"] = np.log1p(d["Volume"].clip(lower=0))
    features = d[["daily_return", "rolling_volatility", "log_volume"]] \
        .replace([np.inf, -np.inf], np.nan).dropna()

    if len(features) < 30:
        return None

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled)

    # أحدث نقطة
    latest = scaled[-1:].reshape(1, -1)
    current_label = int(kmeans.predict(latest)[0])

    # متوسط التقلب لكل مجموعة
    cluster_stats = pd.DataFrame({
        "Cluster": labels,
        "volatility": features["rolling_volatility"].values,
        "return": features["daily_return"].values,
    }).groupby("Cluster").agg(
        mean_vol=("volatility", "mean"),
        mean_ret=("return", "mean")).reset_index()

    # ترتيب المجموعات حسب التقلب
    cluster_stats["rank"] = cluster_stats["mean_vol"].rank()
    regime_map = {0: "هادئ", 1: "متوسط", 2: "متقلب"}
    # ترتيب حسب التقلب
    sorted_clusters = cluster_stats.sort_values("mean_vol")
    regime_names = {}
    for i, (_, row) in enumerate(sorted_clusters.iterrows()):
        regime_names[int(row["Cluster"])] = ["هادئ", "متوسط", "متقلب"][i]

    current_regime = regime_names.get(current_label, "غير معروف")
    current_vol = float(features["rolling_volatility"].iloc[-1])
    mean_vol = float(cluster_stats["mean_vol"].mean())

    return {
        "current_regime": current_regime,
        "current_volatility": current_vol,
        "avg_volatility": mean_vol,
        "is_high_volatility": current_vol > mean_vol * 1.3,
        "recommendation": (
            " السوق متقلب جداً — التوقعات أقل موثوقية، استخدم نطاقات أوسع."
            if current_vol > mean_vol * 1.3
            else " السوق في حالة طبيعية — توقعات أكثر موثوقية."
        ),
    }


