"""Coordinates data, analysis, and ML modules for the UI.

This is the only layer the UI should call for end-to-end workflows.
"""
from importlib import import_module

def check_component(module_path: str, required_functions: list[str]) -> dict:
    """Check whether a module and its required callable functions are available."""
    try:
        module = import_module(module_path)
    except Exception as exc:
        return {"ready": False, "module": module_path, "missing": required_functions,
                "error": f"{type(exc).__name__}: {exc}"}

    missing = [
        name for name in required_functions
        if not callable(getattr(module, name, None))
    ]
    return {
        "ready": not missing,
        "module": module_path,
        "missing": missing,
        "error": None,
    }

def get_team_status() -> dict:
    """Return readiness status for each contributor-owned component."""
    return {
        "data": check_component(
            "src.data.data_fetcher",
            ["fetch_market_data"],
        ),
        "analysis": check_component(
            "src.analysis.technical_indicators",
            ["calculate_technical_indicators"],
        ),
        "machine_learning": check_component(
            "src.machine_learning.model_trainer",
            ["train_models"],
        ),
    }

def run_pipeline(symbol: str, period: str = "1y"):
    """Run the agreed end-to-end workflow.

    TODO: Implement after API_CONTRACTS.md is approved and member functions exist.
    Missing implementations should be reported to the UI, not replaced with fake data.
    """
    raise NotImplementedError("Integration owner: connect the approved team functions")
