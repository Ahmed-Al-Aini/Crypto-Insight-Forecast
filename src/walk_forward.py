"""Walk-Forward Validation (WFV) — تحقق متدرج زمني واقعي لسلاسل الأسعار."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .models import EXCLUDED, get_models, MODEL_INFO
from .tuning import tune_model


def _score(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mape = float(np.mean(np.abs((y - pred) / np.maximum(np.abs(y), 1e-9))) * 100)
    r2 = r2_score(y, pred) if len(y) > 1 else float("nan")
    return mae, rmse, mape, r2


def _fold_plan(n, init_train, n_max_folds, test_window):
    """يعيد (plan, step) دائماً — شكل واحد."""
    remaining = n - init_train
    if remaining <= 0:
        return [], 1                          # ← أعد step أيضاً
    step = max(test_window, int(np.ceil(remaining / max(n_max_folds, 1))))
    plan = []
    end = init_train
    while end < n:
        test_end = min(end + test_window, n)
        if end >= test_end:
            break
        plan.append((end, test_end))
        end += step
    return plan, step


def walk_forward_all_models(
    dataset: pd.DataFrame,
    initial_train_frac: float = 0.6,
    n_max_folds: int = 20,
    test_window: int = 1,
    expanding: bool = True,
    tune_initial: bool = True,
    tune_iters: int = 15,
    models_filter: list[str] | None = None,
    on_progress=None,
):
    """
    يشغّل WFV على كل النماذج (أو على مجموعة مختارة).

    - الضبط (إن فُعّل) يحدث مرة واحدة على نافذة التدريب الأولية فقط،
      ثم يُطبَّق نفس التفضيل على كل الطيّات → لا تسريب مستقبلي.
    - كل طيّة تدرّب نسخة جديدة على بيانات حتى نهاية تلك الطيّة،
      ثم تختبر على البيانات التالية مباشرة (دون رؤيتها).
    - expanding=True → نافذة تدريب متوسعة (تتراكم البيانات).
    - expanding=False → نافذة متدرجة (rolling) بحجم ثابت.
    """
    features = [c for c in dataset.columns if c not in EXCLUDED]
    X = dataset[features].astype(float).reset_index(drop=True)
    y = dataset["target"].astype(float).reset_index(drop=True)
    dates = pd.to_datetime(dataset["Date"]).reset_index(drop=True)
    n = len(dataset)
    init_train = max(100, int(n * initial_train_frac))
    if init_train >= n - 5:
        raise ValueError("نافذة التدريب الأولية كبيرة جداً — خفّض النسبة أو أضف بيانات.")

    plan, step = _fold_plan(n, init_train, n_max_folds, test_window)
    if not plan:
        raise ValueError("لا توجد طيّات كافية لتنفيذ WFV.")

    models = get_models()
    if models_filter:
        models = {k: v for k, v in models.items() if k in models_filter}
    if not models:
        raise ValueError("لم يتم اختيار أي نموذج.")

    total_models = len(models)
    all_rows = []

    for i, (name, raw_model) in enumerate(models.items()):
        if on_progress:
            on_progress(i + 1, total_models, name, "تجهيز")

        # ضبط مرة واحدة على بيانات التدريب الأولية فقط
        if tune_initial:
            base_model, _ = tune_model(
                raw_model, name,
                X.iloc[:init_train], y.iloc[:init_train],
                n_splits=3, n_iter=tune_iters,
            )
        else:
            base_model = clone(raw_model).fit(X.iloc[:init_train], y.iloc[:init_train])

        if on_progress:
            on_progress(i + 1, total_models, name, f"{len(plan)} طيّة")

        for fold_id, (end, test_end) in enumerate(plan):
            train_start = 0 if expanding else max(0, end - init_train)
            X_train = X.iloc[train_start:end]
            y_train = y.iloc[train_start:end]
            X_test = X.iloc[end:test_end]
            y_test = y.iloc[end:test_end]

            try:
                fold_model = clone(base_model)
                fold_model.fit(X_train, y_train)
                pred = fold_model.predict(X_test)
            except Exception as exc:
                continue

            mae, rmse, mape, r2 = _score(y_test.to_numpy(), pred)
            all_rows.append({
                "Model": name,
                "Family": MODEL_INFO.get(name, {}).get("family", ""),
                "Fold": fold_id,
                "Train start": dates.iloc[train_start],
                "Train end": dates.iloc[end - 1],
                "Test start": dates.iloc[end],
                "Test end": dates.iloc[test_end - 1],
                "Train size": end - train_start,
                "Test size": test_end - end,
                "MAE": mae, "RMSE": rmse, "MAPE_%": mape, "R2": r2,
                "Actual": float(y_test.iloc[0]),
                "Predicted": float(pred[0]),
            })

    if not all_rows:
        raise ValueError("فشلت كل الطيّات — تحقق من البيانات أو إعدادات WFV.")

    per_fold = pd.DataFrame(all_rows)
    summary = per_fold.groupby(["Model", "Family"]).agg(
        folds=("Fold", "count"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        MAPE_mean=("MAPE_%", "mean"),
        MAPE_std=("MAPE_%", "std"),
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
    ).reset_index()
    summary["Fold_step"] = step
    summary = summary.sort_values("RMSE_mean").reset_index(drop=True)
    return per_fold, summary


def walk_forward_single_model(
    dataset: pd.DataFrame,
    model_name: str,
    initial_train_frac: float = 0.6,
    n_max_folds: int = 20,
    test_window: int = 1,
    expanding: bool = True,
    tune_initial: bool = True,
    tune_iters: int = 15,
):
    """نسخة مخصصة لنموذج واحد (أسرع عند دراسة نموذج بعينه)."""
    return walk_forward_all_models(
        dataset,
        initial_train_frac=initial_train_frac,
        n_max_folds=n_max_folds,
        test_window=test_window,
        expanding=expanding,
        tune_initial=tune_initial,
        tune_iters=tune_iters,
        models_filter=[model_name],
    )


def wfv_signal_accuracy(per_fold: pd.DataFrame, tolerance_pct: float = 2.0):
    """
    يقيس دقة الإشارة:
      - نسبة الطيّات التي كان فيها خطأ التنبؤ ≤ tolerance_pct.
      - الوسيط و 95th percentile لخطأ النسبة.
      - دقة الاتجاه: هل توقع النموذج صعوداً/هبوطاً بشكل صحيح
        مقارنة بآخر سعر معروف في الطيّة نفسها.
    """
    df = per_fold.copy()
    # we only have one-step predictions per fold; compare actual vs predicted
    # and use the previous fold's "Actual" for direction (fallback to same fold).
    df = df.sort_values(["Model", "Fold"]).reset_index(drop=True)
    df["prev_actual"] = df.groupby("Model")["Actual"].shift(1)
    df["error_pct"] = np.abs(
        (df["Predicted"] - df["Actual"]) / np.maximum(np.abs(df["Actual"]), 1e-9)
    ) * 100
    df["within_tolerance"] = df["error_pct"] <= tolerance_pct
    # direction: predicted_delta and actual_delta vs prev fold's actual
    df["pred_delta"] = df["Predicted"] - df["prev_actual"]
    df["actual_delta"] = df["Actual"] - df["prev_actual"]
    df["direction_ok"] = np.sign(df["pred_delta"]) == np.sign(df["actual_delta"])
    # exclude first fold per model (no prev_actual)
    mask = df["prev_actual"].notna()

    out = (
        df[mask]
        .groupby(["Model", "Family"])
        .agg(
            n=("within_tolerance", "count"),
            within_tolerance_pct=("within_tolerance", lambda s: 100 * s.mean()),
            median_error_pct=("error_pct", "median"),
            p95_error_pct=("error_pct", lambda s: float(np.percentile(s, 95))),
            direction_accuracy_pct=("direction_ok", lambda s: 100 * s.mean()),
        )
        .reset_index()
        .sort_values("median_error_pct")
    )
    return out


def recommend_models_from_wfv(summary: pd.DataFrame):
    """
    يعيد توصيتين:
      - best_mean_rmse: أفضل متوسط RMSE (الأدق عموماً).
      - most_stable: أقل RMSE_std (الأكثر ثباتاً عبر الزمن).
      - worst_case_95: أفضل تقدير أسوأ حالة (mean + 1.96*std).
    """
    if summary.empty:
        return {}
    s = summary.copy()
    s["worst_case_rmse"] = s["RMSE_mean"] + 1.96 * s["RMSE_std"].fillna(0)
    return {
        "best_mean_rmse": s.sort_values("RMSE_mean").iloc[0]["Model"],
        "most_stable": s.sort_values(["RMSE_std", "RMSE_mean"]).iloc[0]["Model"],
        "best_worst_case": s.sort_values("worst_case_rmse").iloc[0]["Model"],
        "table": s.sort_values("RMSE_mean").reset_index(drop=True),
    }