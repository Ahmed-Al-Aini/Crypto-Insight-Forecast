"""واجهة موحدة بين صفحات Streamlit ووحدات أعضاء الفريق."""
from __future__ import annotations
import importlib
import inspect

REGISTRY = {
    "data": {
        "label": "مهندس البيانات",
        "functions": {
            "fetch_market_data": ("src.data.data_fetcher", "fetch_market_data"),
            "fetch_live_prices": ("src.data.data_fetcher", "fetch_live_prices"),
            "get_supported_symbols": ("src.data.data_fetcher", "get_supported_symbols"),
            "clean_market_data": ("src.data.data_cleaner", "clean_market_data"),
            "validate_market_data": ("src.data.data_cleaner", "validate_market_data"),
            "save_market_data": ("src.data.database", "save_market_data"),
            "load_market_data": ("src.data.database", "load_market_data"),
            "export_market_data": ("src.data.database", "export_market_data"),
        }},
    "analysis": {
        "label": "محلل البيانات والخصائص",
        "functions": {
            "calculate_technical_indicators": ("src.analysis.technical_indicators", "calculate_technical_indicators"),
            "get_market_summary": ("src.analysis.market_analysis", "get_market_summary"),
            "analyze_market_trend": ("src.analysis.market_analysis", "analyze_market_trend"),
            "calculate_volatility": ("src.analysis.market_analysis", "calculate_volatility"),
            "calculate_returns": ("src.analysis.market_analysis", "calculate_returns"),
            "run_clustering": ("src.analysis.clustering", "run_clustering"),
            "get_cluster_profiles": ("src.analysis.clustering", "get_cluster_profiles"),
        }},
    "ml": {
        "label": "مهندس تعلم الآلة",
        "functions": {
            "prepare_features": ("src.machine_learning.preprocessing", "prepare_features"),
            "split_time_series": ("src.machine_learning.preprocessing", "split_time_series"),
            "scale_features": ("src.machine_learning.preprocessing", "scale_features"),
            "train_models": ("src.machine_learning.model_trainer", "train_models"),
            "train_model": ("src.machine_learning.model_trainer", "train_model"),
            "evaluate_models": ("src.machine_learning.model_evaluator", "evaluate_models"),
            "evaluate_model": ("src.machine_learning.model_evaluator", "evaluate_model"),
            "get_model_metrics": ("src.machine_learning.model_evaluator", "get_model_metrics"),
            "generate_forecast": ("src.machine_learning.forecasting", "generate_forecast"),
            "forecast_price": ("src.machine_learning.forecasting", "forecast_price"),
            "get_forecast_intervals": ("src.machine_learning.forecasting", "get_forecast_intervals"),
        }},
}

def _resolve(module_name, attr):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return None, f"تعذر تحميل {module_name}: {type(exc).__name__}: {exc}"
    fn = getattr(module, attr, None)
    if not callable(fn):
        return None, f"الدالة {attr} غير موجودة في {module_name}."
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        source = ""
    if "raise NotImplementedError" in source or "NotImplementedError()" in source:
        return None, f"الدالة {attr} موجودة لكنها Placeholder."
    return fn, None

def check_function(name):
    for member in REGISTRY.values():
        if name in member["functions"]:
            module, attr = member["functions"][name]
            fn, error = _resolve(module, attr)
            status = "available" if fn else ("placeholder" if "Placeholder" in (error or "") else "missing")
            return {"name": name, "module": module, "attribute": attr, "status": status, "message": error or "جاهزة"}
    return {"name": name, "module": "", "attribute": "", "status": "missing", "message": "الدالة غير مسجلة."}

def get_team_status():
    output = {}
    for key, member in REGISTRY.items():
        output[key] = {"label": member["label"], "functions": [check_function(name) for name in member["functions"]]}
    return output

def safe_call(name, *args, **kwargs):
    for member in REGISTRY.values():
        if name in member["functions"]:
            module, attr = member["functions"][name]
            fn, error = _resolve(module, attr)
            if fn is None:
                state = "placeholder" if "Placeholder" in (error or "") else "missing"
                return {"ok": False, "status": state, "data": None, "message": error}
            try:
                result = fn(*args, **kwargs)
                if result is None:
                    return {"ok": False, "status": "empty", "data": None, "message": "الدالة أعادت None؛ راجع عقد المخرجات."}
                return {"ok": True, "status": "available", "data": result, "message": "تم تنفيذ العملية بنجاح."}
            except Exception as exc:
                return {"ok": False, "status": "runtime_error", "data": None, "message": f"{type(exc).__name__}: {exc}"}
    return {"ok": False, "status": "missing", "data": None, "message": f"الدالة {name} غير موجودة في سجل الربط."}
