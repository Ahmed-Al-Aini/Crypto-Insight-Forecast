from services.application_service import check_function, get_team_status, list_registered_functions

def test_registry_has_functions():
    assert list_registered_functions()

def test_missing_function_is_reported_without_crashing():
    result = check_function("fetch_market_data")
    assert result["status"] in {"available", "missing", "placeholder"}

def test_team_status_structure():
    status = get_team_status()
    assert {"data", "analysis", "ml"} <= set(status)
    for member in status.values():
        assert "functions" in member
