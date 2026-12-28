"""Small helpers for the EDA notebook: rate tables, word gaps, charts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

BLUE = "#257de0"
INK = "#191919"
GREY = "#666666"
GRID = "#e7e7e7"


def set_chart_style() -> None:
    """Use one plain style for every chart."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 10,
        "text.color": INK,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.labelcolor": GREY,
        "axes.edgecolor": "#c2c2c2",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": GREY,
        "ytick.color": GREY,
    })


def relief_by(
    data: pd.DataFrame, column: str, min_rows: int = 300
) -> pd.DataFrame:
    """Return complaints and relief rate per group, highest rate first.

    Groups under min_rows are hidden because their rates are unstable.
    """
    table = data.groupby(column)["relief"].agg(
        complaints="size", relief_rate="mean"
    )
    table = table[table["complaints"] >= min_rows]
    return table.sort_values("relief_rate", ascending=False)


def plot_rates(table: pd.DataFrame, average: float, title: str) -> None:
    """Draw relief rates as horizontal bars with an average line."""
    table = table.sort_values("relief_rate")
    names = [str(name)[:66] for name in table.index]
    values = table["relief_rate"] * 100
    _, ax = plt.subplots(figsize=(9, 0.32 * len(table) + 1.3))
    bars = ax.barh(names, values, color=BLUE, height=0.62)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK, fontsize=9)
    ax.axvline(average * 100, color=GREY, linestyle="--", linewidth=1.5)
    ax.annotate(
        f"Average {average:.1%}", (average * 100, 1),
        xycoords=("data", "axes fraction"), xytext=(4, 2),
        textcoords="offset points", color=GREY, fontsize=9,
    )
    ax.set_xlim(0, max(values.max(), average * 100) * 1.14)
    ax.set_title(title, pad=18)
    ax.set_xlabel("Relief rate (%)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    plt.show()


def word_gaps(
    data: pd.DataFrame, ngram: int, min_rows: int = 500
) -> pd.DataFrame:
    """Compare how often each term appears in relief and other cases."""
    text = (
        data["narrative"].str.lower()
        .str.replace(r"x{2,}|\d+", " ", regex=True)
    )
    counter = CountVectorizer(
        stop_words="english", ngram_range=(ngram, ngram),
        min_df=min_rows, binary=True,
    )
    matrix = counter.fit_transform(text)
    relief = data["relief"].to_numpy() == 1
    table = pd.DataFrame(
        {
            "relief_percent": np.asarray(matrix[relief].mean(axis=0))[0],
            "no_relief_percent": np.asarray(matrix[~relief].mean(axis=0))[0],
        },
        index=counter.get_feature_names_out(),
    ) * 100
    table["gap"] = table["relief_percent"] - table["no_relief_percent"]
    return table.sort_values("gap", ascending=False).round(1)
