"""التنبؤ بسعر العملة في تاريخ مستقبلي يختاره المستخدم."""
from __future__ import annotations
import pandas as pd
from .features import make_supervised_dataset, make_latest_features


def compute_horizon(df: pd.DataFrame, target_date, interval: str) -> int:
    """يحوّل التاريخ المستقبلي إلى عدد فترات من آخر نقطة معروفة."""
    last = pd.to_datetime(df["Date"].iloc[-1], utc=True)
    target = pd.to_datetime(target_date, utc=True)
    if target <= last:
        raise ValueError("التاريخ المستهدف يجب أن يكون بعد آخر نقطة بيانات معروفة.")
    delta = target - last
    if interval == "1h":
        horizon = int(delta.total_seconds() // 3600)
    else:  # daily or higher
        horizon = delta.days
    if horizon < 1:
        raise ValueError("الفارق أقل من فترة واحدة.")
    if horizon > 60:
        raise ValueError(
            f"الأفق {horizon} فترة يتجاوز الحد الآمن (60). "
            "اختر تاريخاً أقرب.")
    return horizon


from .models import forecast_with_model, MODEL_INFO
from .tuning import evaluate_models_tuned

def predict_at_date(df, target_date, interval, model_name=None,
                     tune=True, n_iter=15):
    horizon = compute_horizon(df, target_date, interval)
    supervised = make_supervised_dataset(df, horizon=horizon)
    results, predictions, fitted_models, best_name, tuning_df = \
        evaluate_models_tuned(supervised, test_size=0.2, tune=tune, n_iter=n_iter)
    chosen = model_name or best_name
    latest_x = make_latest_features(df)
    prediction = forecast_with_model(chosen, fitted_models, latest_x)
    row = results[results["Model"] == chosen].iloc[0]
    info = MODEL_INFO.get(chosen, {})
    return {
        "horizon": horizon, "target_date": pd.to_datetime(target_date, utc=True),
        "last_date": df["Date"].iloc[-1], "last_price": float(df["Close"].iloc[-1]),
        "prediction": prediction, "model": chosen, "best_model": best_name,
        "family": info.get("family", ""), "description": info.get("desc", ""),
        "hyperparams": info.get("hyperparams", ""),
        "where_to_edit": info.get("where", ""),
        "mape": float(row["MAPE_%"]), "rmse": float(row["RMSE"]),
        "r2": float(row["R2"]), "tuning_df": tuning_df,
        "results": results, "predictions": predictions,
        "fitted_models": fitted_models, "latest_features": latest_x,
    }


def predict_all_models_at_date(df, target_date, interval, tune=True, n_iter=15):
    horizon = compute_horizon(df, target_date, interval)
    supervised = make_supervised_dataset(df, horizon=horizon)
    results, predictions, fitted_models, _, _ = evaluate_models_tuned(
        supervised, test_size=0.2, tune=tune, n_iter=n_iter)
    latest_x = make_latest_features(df)
    rows = []
    for name in results["Model"]:
        pred = forecast_with_model(name, fitted_models, latest_x)
        row = results[results["Model"] == name].iloc[0]
        rows.append({
            "Model": name, "Family": row["Family"],
            "Prediction": pred,
            "Change_%": (pred / df["Close"].iloc[-1] - 1) * 100,
            "RMSE": row["RMSE"], "MAPE_%": row["MAPE_%"], "R2": row["R2"],
            "Tuned": row["Tuned"],
        })
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def predict_with_interval(df, target_date, interval, model_name=None,
                          tune=True, n_iter=15):
    """
    تنبؤ + فترة ثقة 80%.
    يستخدم GradientBoostingRegressor(loss='quantile') للحدين.
    """
    from sklearn.ensemble import GradientBoostingRegressor
    from .features import make_supervised_dataset, make_latest_features
    from .models import EXCLUDED
    from .future_forecast import compute_horizon

    horizon = compute_horizon(df, target_date, interval)
    supervised = make_supervised_dataset(df, horizon=horizon)
    latest_x = make_latest_features(df)

    features = [c for c in supervised.columns if c not in EXCLUDED]
    X = supervised[features].astype(float)
    y = supervised["target"].astype(float)

    # تدريب 3 نماذج quantile
    preds = {}
    for q, label in [(0.10, "low"), (0.50, "mid"), (0.90, "high")]:
        m = GradientBoostingRegressor(
            loss="quantile", alpha=q,
            n_estimators=200, learning_rate=0.05,
            max_depth=3, random_state=42)
        m.fit(X, y)
        preds[label] = float(m.predict(latest_x)[0])

    return {
        "horizon": horizon,
        "target_date": pd.to_datetime(target_date, utc=True),
        "last_price": float(df["Close"].iloc[-1]),
        "last_date": df["Date"].iloc[-1],
        "prediction": preds["mid"],
        "lower_80": preds["low"],
        "upper_80": preds["high"],
        "interval_width_pct": (preds["high"] - preds["low"]) / max(preds["mid"], 1e-9) * 100,
    }

