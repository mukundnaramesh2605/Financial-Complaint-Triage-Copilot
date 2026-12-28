"""Checks for the label, leakage and time split. No data file needed."""

import pandas as pd
import pytest

from src.data import COLUMNS, LEAKAGE_COLUMNS, prepare, split_by_time


def make_raw(rows: int = 10) -> pd.DataFrame:
    """Build a small table shaped like the output of load_raw."""
    data = pd.DataFrame(
        {name: ["value"] * rows for name in COLUMNS.values()}
    )
    data["complaint_id"] = [str(i) for i in range(rows)]
    data["date_received"] = pd.date_range("2024-01-01", periods=rows)
    data["product"] = [f"product {i % 5}" for i in range(rows)]
    data["narrative"] = [
        f"the bank charged me fee number {i}" for i in range(rows)
    ]
    data["company_response"] = "Closed with explanation"
    return data


def test_relief_labels():
    raw = make_raw()
    raw.loc[0, "company_response"] = "Closed with monetary relief"
    raw.loc[1, "company_response"] = "Closed with non-monetary relief"
    raw.loc[2, "company_response"] = "Closed without relief"
    clean, _ = prepare(raw)
    assert clean["relief"].tolist() == [1, 1] + [0] * 8


def test_open_cases_are_removed():
    raw = make_raw()
    raw.loc[0, "company_response"] = "In progress"
    clean, _ = prepare(raw)
    assert "0" not in set(clean["complaint_id"])


def test_unknown_category_stops_the_run():
    raw = make_raw()
    raw.loc[0, "company_response"] = "Something new"
    with pytest.raises(ValueError, match="Something new"):
        prepare(raw)


def test_leakage_columns_are_gone():
    clean, _ = prepare(make_raw())
    assert not set(LEAKAGE_COLUMNS) & set(clean.columns)


def test_repeated_text_keeps_the_earliest():
    raw = make_raw()
    raw.loc[9, "narrative"] = "The bank charged me XXXX fee number 0!"
    clean, _ = prepare(raw)
    assert "0" in set(clean["complaint_id"])
    assert "9" not in set(clean["complaint_id"])


def test_holdout_is_strictly_later():
    clean, _ = prepare(make_raw())
    train, holdout = split_by_time(clean)
    assert train["date_received"].max() < holdout["date_received"].min()
    assert len(train) + len(holdout) == len(clean)
