"""Basic application structure tests."""

def test_project_packages_importable():
    import src.data
    import src.analysis
    import src.machine_learning
    import ui
    import services
