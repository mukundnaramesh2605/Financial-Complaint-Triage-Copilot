"""Hold-out checks: review queues, groups, companies and calibration."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, REVIEW_CAPACITY
from src.eda import BLUE, GRID, GREY
from src.model import score_flags, top_share


def compare_queues(data: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Compare three ways to pick the 20 percent that gets reviewed."""
    relief = data["relief"].to_numpy()
    age = -data["date_received"].astype("int64").to_numpy(dtype=float)
    noise = np.random.default_rng(RANDOM_STATE).random(len(data))
    queues = {"Model": scores, "Random": noise, "Oldest first": age}
    rows = {}
    for name, order in queues.items():
        chosen = top_share(order)
        rows[name] = {
            "reviewed": int(chosen.sum()),
            "relief_cases_found": int(relief[chosen].sum()),
            "share_of_relief_found": relief[chosen].sum() / relief.sum(),
        }
    return pd.DataFrame(rows).T


def check_groups(
    data: pd.DataFrame, flagged: np.ndarray, column: str
) -> pd.DataFrame:
    """Show how the saved cutoff treats each group."""
    rows = {}
    for group, part in data.assign(flagged=flagged).groupby(column):
        result = score_flags(
            part["relief"].to_numpy(), part["flagged"].to_numpy()
        )
        rows[group] = {
            "complaints": len(part),
            "relief_rate": part["relief"].mean(),
            "share_flagged": part["flagged"].mean(),
            "recall": result["recall"],
            "precision": result["precision"],
        }
    table = pd.DataFrame(rows).T.sort_values("complaints", ascending=False)
    return table.astype({"complaints": int})


def rank_within_company(
    data: pd.DataFrame, scores: np.ndarray, min_relief: int = 30
) -> pd.DataFrame:
    """Rank each company's complaints separately.

    A real bank only sees its own complaints, so company identity cannot
    help there. Random ranking finds about 20 percent of relief cases.
    """
    rows = {}
    for company, part in data.assign(score=scores).groupby("company"):
        found = int(part["relief"].sum())
        if found < min_relief or found == len(part):
            continue
        chosen = top_share(part["score"].to_numpy())
        rows[company] = {
            "complaints": len(part),
            "relief_cases": found,
            "relief_rate": part["relief"].mean(),
            "recall_top20": part.loc[chosen, "relief"].sum() / found,
        }
    table = pd.DataFrame(rows).T.sort_values("relief_cases", ascending=False)
    return table.astype({"complaints": int, "relief_cases": int})


def check_calibration(
    relief: np.ndarray, scores: np.ndarray, bins: int = 10
) -> pd.DataFrame:
    """Compare predicted and actual relief rates in equal-sized groups."""
    table = pd.DataFrame({"relief": relief, "score": scores})
    table["band"] = pd.qcut(table["score"], bins, labels=False) + 1
    return table.groupby("band").agg(
        complaints=("relief", "size"),
        predicted=("score", "mean"),
        actual=("relief", "mean"),
    )


def plot_gains(relief: np.ndarray, scores: np.ndarray) -> None:
    """Plot relief cases found against complaints reviewed."""
    order = np.argsort(-scores, kind="stable")
    found = np.cumsum(relief[order]) / relief.sum() * 100
    reviewed = np.arange(1, len(relief) + 1) / len(relief) * 100
    at_capacity = found[int(np.ceil(len(relief) * REVIEW_CAPACITY)) - 1]
    capacity = REVIEW_CAPACITY * 100

    _, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(reviewed, found, color=BLUE, linewidth=2)
    ax.plot([0, 100], [0, 100], color=GREY, linewidth=1.5, linestyle="--")
    ax.plot(capacity, at_capacity, "o", color=BLUE, markersize=8)
    ax.annotate(
        f"Model: {at_capacity:.0f}% found at {capacity:.0f}% reviewed",
        (capacity, at_capacity), xytext=(12, -14),
        textcoords="offset points",
    )
    ax.annotate("Random order", (72, 64), color=GREY)
    ax.set_xlabel("Complaints reviewed (%)")
    ax.set_ylabel("Relief cases found (%)")
    ax.set_title("Relief cases found as reviewers work down the queue")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    plt.show()
