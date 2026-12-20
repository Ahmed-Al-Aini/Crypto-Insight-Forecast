"""طبقة الربط بين واجهة Streamlit ووحدات الفريق."""
from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
from typing import Any

# يجب أن تبقى هذه المسارات وأسماء الدوال متوافقة مع docs/API_CONTRACTS.md.
REGISTRY = {
    "data": {
        "label": "مهندس البيانات",
        "functions": {
            "fetch_market_data": ("src.data.data_fetcher", "fetch_market_data"),
            "clean_market_data": ("src.data.data_cleaner", "clean_market_data"),
            "save_market_data": ("src.data.database", "save_market_data"),
            "load_market_data": ("src.data.database", "load_market_data"),
        },
    },
    "analysis": {
        "label": "محلل البيانات والخصائص",
        "functions": {
            "calculate_technical_indicators": (
                "src.analysis.technical_indicators", "calculate_technical_indicators"
            ),
            "analyze_market": ("src.analysis.market_analysis", "analyze_market"),
            "cluster_market": ("src.analysis.clustering", "cluster_market"),
        },
    },
    "ml": {
        "label": "مهندس تعلم الآلة",
        "functions": {
            "prepare_training_data": (
                "src.machine_learning.preprocessing", "prepare_training_data"
            ),
            "train_models": ("src.machine_learning.model_trainer", "train_models"),
            "evaluate_models": (
                "src.machine_learning.model_evaluator", "evaluate_models"
            ),
            "forecast_prices": ("src.machine_learning.forecasting", "forecast_prices"),
        },
    },
}


def _has_not_implemented(function: Any) -> bool:
    """Return True when the function body explicitly raises NotImplementedError."""
    try:
        source = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise) or node.exc is None:
            continue
        expression = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        if isinstance(expression, ast.Name) and expression.id == "NotImplementedError":
            return True
    return False


def _resolve(module_name: str, attribute: str):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # preserve the import error for the UI
        return None, f"تعذر تحميل {module_name}: {type(exc).__name__}: {exc}"

    function = getattr(module, attribute, None)
    if not callable(function):
        return None, f"الدالة {attribute} غير موجودة في {module_name}."
    if _has_not_implemented(function):
        return None, f"الدالة {attribute} موجودة لكنها لم تُنفذ بعد."
    return function, None


def list_registered_functions() -> list[dict[str, str]]:
    """Return a flat, inspectable list of registered team API functions."""
    return [
        {
            "member": member_key,
            "label": member["label"],
            "name": name,
            "module": module_name,
            "attribute": attribute,
        }
        for member_key, member in REGISTRY.items()
        for name, (module_name, attribute) in member["functions"].items()
    ]


def check_function(name: str) -> dict[str, str]:
    """Report whether a registered API function is implemented and callable."""
    for member in REGISTRY.values():
        if name in member["functions"]:
            module_name, attribute = member["functions"][name]
            function, error = _resolve(module_name, attribute)
            if function is not None:
                status, message = "available", "جاهزة"
            elif "لم تُنفذ بعد" in (error or ""):
                status, message = "placeholder", error
            else:
                status, message = "missing", error or "الدالة غير متاحة."
            return {
                "name": name,
                "module": module_name,
                "attribute": attribute,
                "status": status,
                "message": message,
            }
    return {
        "name": name,
        "module": "",
        "attribute": "",
        "status": "missing",
        "message": "الدالة غير مسجلة في عقد الربط.",
    }


def get_team_status() -> dict[str, dict[str, Any]]:
    """Return implementation status grouped by contributor role."""
    return {
        member_key: {
            "label": member["label"],
            "functions": [
                check_function(name) for name in member["functions"]
            ],
        }
        for member_key, member in REGISTRY.items()
    }


def safe_call(name: str, *args, **kwargs) -> dict[str, Any]:
    """Call a registered function and turn failures into a stable UI result."""
    registration = next(
        (
            (module_name, attribute)
            for member in REGISTRY.values()
            for registered_name, (module_name, attribute) in member["functions"].items()
            if registered_name == name
        ),
        None,
    )
    if registration is None:
        return {
            "ok": False,
            "status": "missing",
            "data": None,
            "message": f"الدالة {name} غير موجودة في سجل الربط.",
        }

    module_name, attribute = registration
    function, error = _resolve(module_name, attribute)
    if function is None:
        status = "placeholder" if "لم تُنفذ بعد" in (error or "") else "missing"
        return {"ok": False, "status": status, "data": None, "message": error}

    try:
        result = function(*args, **kwargs)
    except Exception as exc:
        return {
            "ok": False,
            "status": "runtime_error",
            "data": None,
            "message": f"{type(exc).__name__}: {exc}",
        }
    if result is None:
        return {
            "ok": False,
            "status": "empty",
            "data": None,
            "message": "أعادت الدالة None؛ راجع عقد المخرجات.",
        }
    return {
        "ok": True,
        "status": "available",
        "data": result,
        "message": "تم تنفيذ العملية بنجاح.",
    }
