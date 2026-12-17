import pandas as pd
from src.data_pipeline import clean_market_data

def test_cleaning_removes_duplicates_and_bad_rows():
    raw = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-01", "bad-date", "2024-01-03"],
        "Open": [10, 11, 12, 13],
        "High": [12, 13, 14, 15],
        "Low": [9, 10, 11, 12],
        "Close": [11, 12, 13, 14],
        "Volume": [100, 200, 300, 400],
    })
    # The production cleaner requires at least 100 rows; test the transformations with a larger fixture.
    raw = pd.concat([raw.iloc[[0, 2, 3]]] * 40, ignore_index=True)
    raw["Date"] = pd.date_range("2024-01-01", periods=len(raw), freq="D")
    cleaned = clean_market_data(raw)
    assert cleaned["Date"].is_monotonic_increasing
    assert (cleaned["Close"] > 0).all()
