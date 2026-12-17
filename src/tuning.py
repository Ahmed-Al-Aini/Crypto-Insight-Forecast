"""ضبط المعاملات الفائقة لكل خوارزمية باستخدام TimeSeriesSplit — بلا تسريب زمني."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# شبكات المعاملات — المفتاح = اسم النموذج في get_models()
# أسماء معاملات Pipeline تستخدم اسم الخطوة، مثل: kneighborsregressor__n_neighbors
# ============================================================


TUNING_GRIDS = {
    "Dummy Baseline": None,
    "Naive Persistence": None,
    "Zero Return": None,
    "Linear Regression": None,
    "Lasso": {
        "regressor__lasso__alpha": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5, 1.0],
    },
    "Ridge": {
        "regressor__ridge__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "KNN": {
        "kneighborsregressor__n_neighbors": [3, 5, 7, 11, 15, 21, 31],
        "kneighborsregressor__weights": ["uniform", "distance"],
        "kneighborsregressor__p": [1, 2],
    },
    "SVR (RBF)": {
        "svr__C": [0.1, 1, 10, 50, 100, 500],
        "svr__epsilon": [0.001, 0.01, 0.05, 0.1, 0.5],
        "svr__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    },
    "Decision Tree": {
        "max_depth": [4, 6, 8, 10, 12, 16, None],
        "min_samples_leaf": [1, 2, 4, 8, 16],
        "min_samples_split": [2, 5, 10, 20],
    },
    "Random Forest": {
        "n_estimators": [150, 250, 400],
        "max_depth": [8, 12, 16, 20, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "min_samples_split": [2, 5, 10],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    "Extra Trees": {
        "n_estimators": [150, 250, 400],
        "max_depth": [8, 12, 16, 20, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "min_samples_split": [2, 5, 10],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4, 5],
        "subsample": [0.7, 0.85, 1.0],
    },
    "Hist Gradient Boosting": {
        "max_iter": [100, 200, 300],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    "AdaBoost": {
        "n_estimators": [100, 150, 250, 400],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.5],
    },
}


def _grid_size(grid):
    if not grid:
        return 0
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


def _score(y, pred):
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mape = np.mean(np.abs((y - pred) / np.maximum(np.abs(y), 1e-9))) * 100
    return mae, rmse, mape, r2_score(y, pred)


def tune_model(model, name, X_train, y_train, n_splits=3, n_iter=20):
    """
    يضبط معاملات النموذج على مجموعة التدريب فقط باستخدام TimeSeriesSplit.
    - إذا كانت الشبكة صغيرة (≤ n_iter) → GridSearchCV كامل.
    - إذا كبيرة → RandomizedSearchCV بـ n_iter تجربة.
    المعيار: neg_root_mean_squared_error.
    """
    grid = TUNING_GRIDS.get(name)
    if not grid:
        return clone(model).fit(X_train, y_train), {
            "tuned": False, "grid_size": 0, "search_type": "—",
            "best_params": {}, "best_cv_rmse": np.nan,
        }

    tscv = TimeSeriesSplit(n_splits=n_splits)
    total = _grid_size(grid)

    if total <= n_iter:
        search = GridSearchCV(
            model, grid, cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1, refit=True)
        search_type = "grid"
    else:
        search = RandomizedSearchCV(
            model, grid, n_iter=n_iter, cv=tscv,
            scoring="neg_root_mean_squared_error",
            random_state=42, n_jobs=-1, refit=True)
        search_type = "random"

    search.fit(X_train, y_train)
    return search.best_estimator_, {
        "tuned": True, "grid_size": total, "search_type": search_type,
        "best_params": search.best_params_,
        "best_cv_rmse": float(-search.best_score_),
    }


def evaluate_models_tuned(dataset, test_size=0.2, tune=True, n_iter=20,
                          on_progress=None):
    """
    الإصدار المُحسَّن من evaluate_models:
      - التقسيم الزمني: أول 80% تدريب (يُقسَّم داخلياً بـ TimeSeriesSplit للضبط)، آخر 20% اختبار.
      - الضبط يحدث فقط على مجموعة التدريب → لا تسريب معلومات مستقبلية.
      - يعيد: results, predictions, fitted_models, best_name, tuning_info.
    """
    from .models import EXCLUDED, get_models, MODEL_INFO

    features = [c for c in dataset.columns if c not in EXCLUDED]
    X = dataset[features].astype(float)
    y = dataset["target"].astype(float)
    split = int(len(dataset) * (1 - test_size))
    if split < 100 or len(dataset) - split < 10:
        raise ValueError("بيانات التدريب أو الاختبار قليلة جداً.")

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    rows, tuning_rows, pred_frames, fitted = [], [], [], {}
    models = get_models()
    total_models = len(models)

    for i, (name, model) in enumerate(models.items()):
        if on_progress:
            on_progress(i + 1, total_models, name)

        if tune:
            best, info = tune_model(model, name, X_train, y_train,
                                     n_iter=n_iter)
        else:
            best = clone(model).fit(X_train, y_train)
            info = {"tuned": False, "grid_size": 0, "search_type": "—",
                    "best_params": {}, "best_cv_rmse": np.nan}

        pred = best.predict(X_test)
        mae, rmse, mape, r2 = _score(y_test.to_numpy(), pred)

        rows.append({
            "Model": name,
            "Family": MODEL_INFO.get(name, {}).get("family", ""),
            "MAE": mae, "RMSE": rmse, "MAPE_%": mape, "R2": r2,
            "Tuned": info["tuned"],
        })
        tuning_rows.append({
            "Model": name,
            "Tuned": info["tuned"],
            "Search": info["search_type"],
            "Grid size": info["grid_size"],
            "Best CV RMSE": info["best_cv_rmse"],
            "Best params": str(info["best_params"])[:250],
        })
        pred_frames.append(pd.DataFrame({
            "Date": dataset["Date"].iloc[split:].to_numpy(),
            "Actual": y_test.to_numpy(), "Predicted": pred, "Model": name,
        }))
        fitted[name] = best

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    tuning_df = pd.DataFrame(tuning_rows)
    predictions = pd.concat(pred_frames, ignore_index=True)
    return results, predictions, fitted, results.iloc[0]["Model"], tuning_df