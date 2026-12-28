"""Checks for the hold-out tables, using a model that ranks perfectly."""

import matplotlib
import numpy as np
import pandas as pd

from src import evaluation as ev

matplotlib.use("Agg")


def make_holdout(rows: int = 200) -> tuple[pd.DataFrame, np.ndarray]:
    """Relief falls on every fifth row, and the scores know it."""
    relief = (np.arange(rows) % 5 == 0).astype(int)
    data = pd.DataFrame({
        "relief": relief,
        "date_received": pd.date_range("2026-01-01", periods=rows),
        "company": np.where(np.arange(rows) < rows / 2, "A", "B"),
    })
    return data, relief * 0.8 + np.linspace(0, 0.1, rows)


def test_queues():
    data, scores = make_holdout()
    table = ev.compare_queues(data, scores)
    assert table.loc["Model", "share_of_relief_found"] == 1.0
    assert table.loc["Oldest first", "share_of_relief_found"] == 0.2
    assert (table["reviewed"] == 40).all()


def test_oldest_first_really_picks_the_oldest():
    data, scores = make_holdout()
    data["relief"] = (np.arange(len(data)) < 10).astype(int)
    table = ev.compare_queues(data, scores)
    assert table.loc["Oldest first", "share_of_relief_found"] == 1.0


def test_groups_and_companies():
    data, scores = make_holdout()
    groups = ev.check_groups(data, scores >= 0.5, "company")
    assert groups.loc["A", "recall"] == 1.0
    ranked = ev.rank_within_company(data, scores, min_relief=5)
    assert ranked["recall_top20"].tolist() == [1.0, 1.0]
    assert ev.rank_within_company(data, scores, min_relief=20).shape[0] == 2


def test_calibration_and_plot():
    data, scores = make_holdout()
    table = ev.check_calibration(data["relief"].to_numpy(), scores)
    assert len(table) == 10
    assert table["predicted"].is_monotonic_increasing
    ev.plot_gains(data["relief"].to_numpy(), scores)
