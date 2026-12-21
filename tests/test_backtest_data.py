import csv
from pathlib import Path

import pytest


@pytest.mark.parametrize("filename", ["historical_returns.csv", "historical_returns_vt.csv"])
def test_historical_csv_has_required_columns_and_row_count(filename):
    path = Path(__file__).parent.parent / "data" / filename
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 56
    required_cols = {"Year", "Global_Market_Return", "Inflation_Rate", "Cash_Yield"}
    assert required_cols.issubset(rows[0].keys())
    assert rows[0]["Year"] == "1970"
    assert rows[-1]["Year"] == "2025"


def test_vt_1977_return_corrected_to_msci_world():
    path = Path(__file__).parent.parent / "data" / "historical_returns_vt.csv"
    with open(path, newline="", encoding="utf-8") as f:
        by_year = {r["Year"]: r for r in csv.DictReader(f)}
    assert float(by_year["1977"]["Global_Market_Return"]) == pytest.approx(0.05)
