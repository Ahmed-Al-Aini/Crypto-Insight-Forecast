from services.application_service import get_team_status, safe_call


def test_team_status_contains_all_contributors():
    assert set(get_team_status()) == {"data", "analysis", "machine_learning"}


def test_safe_call_returns_structured_result_for_missing_function():
    result = safe_call("function_not_in_contract")
    assert result["ok"] is False
    assert result["status"] == "error"
