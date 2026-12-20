import pandas as pd

from ui.dashboard import _market_metrics


def test_market_metrics_are_derived_from_loaded_rows():
    data = pd.DataFrame(
        {
            "Close": [100.0, 110.0],
            "Volume": [200.0, 250.0],
        }
    )

    result = _market_metrics(data)

    assert result["price"] == "110.0000"
    assert result["change"] == "+10.00%"
    assert result["volume"] == "250"
    assert result["rows"] == "2"


def test_market_metrics_do_not_invent_values_without_data():
    result = _market_metrics(pd.DataFrame())

    assert result["price"] == "—"
    assert result["change"] == "—"
    assert result["volume"] == "—"
    assert result["rows"] == "—"
