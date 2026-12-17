"""نموذج تصنيف للتنبؤ باتجاه السعر (صعود/هبوط)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


def train_direction_model(dataset, horizon_returns=None, test_size=0.2):
    """
    يتدرب على: هل السعر سيرتفع أم سينخفض؟
    target = 1 إذا target > close_lag_1، else 0.
    """
    from .models import EXCLUDED
    features = [c for c in dataset.columns if c not in EXCLUDED]
    X = dataset[features].astype(float)
    y = (dataset["target"] > dataset["close_lag_1"]).astype(int)

    split = int(len(dataset) * (1 - test_size))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = make_pipeline(
        StandardScaler(),
        GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, random_state=42))
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, pred)
    return {
        "model": model,
        "accuracy": acc,
        "report": classification_report(y_test, pred, output_dict=True),
        "probabilities": proba,
        "test_actual": y_test.values,
    }


def predict_direction(direction_model, latest_x):
    """يعيد احتمالية الصعود (0-1)."""
    proba = direction_model["model"].predict_proba(latest_x)[0]
    return {
        "up_probability": float(proba[1]),
        "down_probability": float(proba[0]),
        "prediction": "صعود" if proba[1] > 0.5 else "هبوط",
        "confidence": f"{max(proba) * 100:.1f}%",
    }