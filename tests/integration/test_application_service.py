from services.application_service import (
    check_function,
    get_team_status,
    list_registered_functions,
    safe_call,
)


def test_registry_has_functions():
    functions = list_registered_functions()

    assert functions
    assert {item["name"] for item in functions} >= {
        "fetch_market_data",
        "calculate_technical_indicators",
        "prepare_training_data",
        "forecast_prices",
    }


def test_missing_function_is_reported_without_crashing():
    result = check_function("function_that_is_not_registered")

    assert result["status"] == "missing"
    assert result["message"]


def test_team_status_structure():
    status = get_team_status()

    assert set(status) == {"data", "analysis", "ml"}
    for member in status.values():
        assert "label" in member
        assert "functions" in member


def test_safe_call_for_unknown_function_returns_stable_error():
    result = safe_call("function_that_is_not_registered")

    assert result == {
        "ok": False,
        "status": "missing",
        "data": None,
        "message": "الدالة function_that_is_not_registered غير موجودة في سجل الربط.",
    }
