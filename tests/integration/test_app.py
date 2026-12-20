"""Integration checks for component availability."""
from services.application_service import get_team_status

def test_team_status_has_expected_components():
    status = get_team_status()
    assert set(status) == {"data", "analysis", "machine_learning"}
    assert all("ready" in item for item in status.values())
