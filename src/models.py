"""نماذج التعلم الآلي — بدون تسريب، بدون تكرار."""
import warnings
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.exceptions import ConvergenceWarning

from src.features import NON_FEATURE_COLS
from src.tuning import tune_model

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ═══════════════════════════════════════════════════════════
# لا شيء من أعمدة الأسعار الخام أو الأهداف يدخل كخاصية
# ═══════════════════════════════════════════════════════════
EXCLUDED = set(NON_FEATURE_COLS)


class NaivePersistence(BaseEstimator, RegressorMixin):
    """يتنبأ بسعر الأمس — المرجع الحقيقي."""
    def fit(self, X, y):
        return self
    def predict(self, X):
        if hasattr(X, "columns") and "close_lag_1" in X.columns:
            return X["close_lag_1"].values
        return X.iloc[:, 0].values


class ZeroReturn(BaseEstimator, RegressorMixin):
    """يتنبأ بأن السعر لن يتغير (نفس المرجع عملياً)."""
    def fit(self, X, y):
        return self
    def predict(self, X):
        if hasattr(X, "columns") and "close_lag_1" in X.columns:
            return X["close_lag_1"].values
        return X.iloc[:, 0].values


MODEL_INFO = {
    "Dummy Baseline": {
        "family": "Baseline",
        "desc": "تنبؤ ثابت بالوسيط — مرجع أدنى.",
        "hyperparams": "DummyRegressor(strategy='median')",
        "where": "models.py → get_models()['Dummy Baseline']",
    },
    " Naive Persistence": {
        "family": "Baseline",
        "desc": "يتنبأ بسعر الأمس — المرجع الحقيقي للأسعار.",
        "hyperparams": "close_lag_1 مباشرة",
        "where": "models.py → NaivePersistence",
    },
    " Zero Return": {
        "family": "Baseline",
        "desc": "يتنبأ بعدم التغير — يقيس هل النموذج يضيف قيمة.",
        "hyperparams": "close_lag_1 مباشرة",
        "where": "models.py → ZeroReturn",
    },
    "Linear Regression": {
        "family": "Linear",
        "desc": "انحدار خطي عادي.",
        "hyperparams": "StandardScaler + LinearRegression",
        "where": "models.py → get_models()['Linear Regression']",
    },
    "Ridge": {
        "family": "Linear",
        "desc": "انحدار خطي بتنظيم L2.",
        "hyperparams": "TransformedTargetRegressor + StandardScaler + Ridge(alpha=1.0)",
        "where": "models.py → get_models()['Ridge']",
    },
    "Lasso": {
        "family": "Linear",
        "desc": "انحدار خطي بتنظيم L1 (اختيار خصائص).",
        "hyperparams": "TransformedTargetRegressor + StandardScaler + Lasso(alpha=0.01, max_iter=50000, tol=1e-3)",
        "where": "models.py → get_models()['Lasso']",
    },
    "KNN": {
        "family": "Instance-based",
        "desc": "أقرب K جيران.",
        "hyperparams": "StandardScaler + KNeighborsRegressor(n_neighbors=7, weights='distance')",
        "where": "models.py → get_models()['KNN']",
    },
    "SVR (RBF)": {
        "family": "Kernel",
        "desc": "انحدار دعم بنواة RBF.",
        "hyperparams": "StandardScaler + SVR(C=10, epsilon=0.1)",
        "where": "models.py → get_models()['SVR (RBF)']",
    },
    "Decision Tree": {
        "family": "Tree",
        "desc": "شجرة قرار واحدة.",
        "hyperparams": "max_depth=8, min_samples_leaf=4",
        "where": "models.py → get_models()['Decision Tree']",
    },
    "Random Forest": {
        "family": "Ensemble",
        "desc": "غابة عشوائية.",
        "hyperparams": "n_estimators=250, max_depth=12, min_samples_leaf=2",
        "where": "models.py → get_models()['Random Forest']",
    },
    "Extra Trees": {
        "family": "Ensemble",
        "desc": "أشجار عشوائية إضافية.",
        "hyperparams": "n_estimators=250, max_depth=12, min_samples_leaf=2",
        "where": "models.py → get_models()['Extra Trees']",
    },
    "Gradient Boosting": {
        "family": "Ensemble",
        "desc": "تعزيز تدريجي كلاسيكي.",
        "hyperparams": "n_estimators=200, learning_rate=0.03, max_depth=2",
        "where": "models.py → get_models()['Gradient Boosting']",
    },
    "Hist Gradient Boosting": {
        "family": "Ensemble",
        "desc": "تعزيز سريع عبر هيستوغرامات.",
        "hyperparams": "max_iter=200, learning_rate=0.05, max_leaf_nodes=15",
        "where": "models.py → get_models()['Hist Gradient Boosting']",
    },
    "AdaBoost": {
        "family": "Ensemble",
        "desc": "تعزيز تكيفي.",
        "hyperparams": "n_estimators=150, learning_rate=0.03",
        "where": "models.py → get_models()['AdaBoost']",
    },
}

MODEL_FAMILIES = ["Baseline", "Linear", "Instance-based", "Kernel", "Tree", "Ensemble"]


def get_models():
    """يعيد قاموس كل النماذج — بلا تكرار."""
    return {
        # Baseline
        "Dummy Baseline": DummyRegressor(strategy="median"),
        " Naive Persistence": NaivePersistence(),
        " Zero Return": ZeroReturn(),
        # Linear
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            transformer=StandardScaler()),
        "Lasso": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                Lasso(alpha=0.01, max_iter=50000, tol=1e-3)),
            transformer=StandardScaler()),
        # Instance / Kernel
        "KNN": make_pipeline(StandardScaler(),
                             KNeighborsRegressor(n_neighbors=7, weights="distance")),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.1)),
        # Trees / Ensembles
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=4, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=250, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=2, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=42),
        "AdaBoost": AdaBoostRegressor(n_estimators=150, learning_rate=0.03, random_state=42),
    }


def get_models_by_family():
    groups = {f: [] for f in MODEL_FAMILIES}
    for name, info in MODEL_INFO.items():
        groups[info["family"]].append(name)
    return groups


def _score(y, pred, y_prev=None):
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mape = np.mean(np.abs((y - pred) / np.maximum(np.abs(y), 1e-9))) * 100
    r2 = r2_score(y, pred)
    dir_acc = np.nan
    if y_prev is not None:
        dir_acc = 100 * np.mean(np.sign(y - y_prev) == np.sign(pred - y_prev))
    return mae, rmse, mape, r2, dir_acc


def evaluate_models_cv(dataset, n_splits=3):
    features = [c for c in dataset.columns if c not in EXCLUDED]
    X, y = dataset[features].astype(float), dataset["target"].astype(float)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for name, model in get_models().items():
        fold_scores = []
        for tr, va in tscv.split(X):
            m = clone(model)
            m.fit(X.iloc[tr], y.iloc[tr])
            pred = m.predict(X.iloc[va])
            fold_scores.append(_score(y.iloc[va].to_numpy(), pred))
        arr = np.array(fold_scores)
        rows.append({
            "Model": name,
            "Family": MODEL_INFO.get(name, {}).get("family", ""),
            "MAE": arr[:, 0].mean(),
            "RMSE": arr[:, 1].mean(),
            "MAPE_%": arr[:, 2].mean(),
            "R2": arr[:, 3].mean(),
            "RMSE_std": arr[:, 1].std(),
        })
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def fit_best_model(model, dataset):
    features = [c for c in dataset.columns if c not in EXCLUDED]
    model.fit(dataset[features].astype(float), dataset["target"].astype(float))
    return model


def forecast_with_model(model_name, fitted_models, latest_features):
    if model_name not in fitted_models:
        raise ValueError(f"النموذج {model_name} غير مدرَّب.")
    return float(fitted_models[model_name].predict(latest_features)[0])


def forecast_price(model, latest_features):
    return float(model.predict(latest_features)[0])


def get_feature_importance(model, feature_names):
    est = model
    if hasattr(est, "regressor_"):
        est = est.regressor_
    if hasattr(est, "named_steps"):
        est = list(est.named_steps.values())[-1]
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_)
    elif hasattr(est, "coef_"):
        imp = np.abs(np.asarray(est.coef_)).ravel()
    else:
        return None
    df = pd.DataFrame({"Feature": list(feature_names), "Importance": imp})
    df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
    total = max(df["Importance"].sum(), 1e-9)
    df["Importance_%"] = 100 * df["Importance"] / total
    return df


def ensemble_forecast(fitted_models, top_models, latest_x):
    preds = []
    for name in top_models:
        if name in fitted_models:
            try:
                preds.append(float(fitted_models[name].predict(latest_x)[0]))
            except Exception:
                continue
    if not preds:
        return None
    preds = np.array(preds)
    return {
        "median": float(np.median(preds)),
        "mean": float(np.mean(preds)),
        "std": float(np.std(preds)),
        "min": float(np.min(preds)),
        "max": float(np.max(preds)),
        "all": preds,
        "models": top_models,
    }