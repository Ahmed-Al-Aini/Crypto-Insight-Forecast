from services.application_service import get_team_status


def test_team_status_has_expected_components():
    status = get_team_status()

    assert set(status) == {"data", "analysis", "ml"}
    for component in status.values():
        assert "label" in component
        assert isinstance(component["functions"], list)
        assert all(
            {"name", "status", "message"} <= set(function)
            for function in component["functions"]
        )
