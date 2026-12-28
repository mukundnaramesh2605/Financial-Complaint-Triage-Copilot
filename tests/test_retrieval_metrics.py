"""Checks retrieval metrics against values worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from src import retrieval_metrics as rm


def make_judged() -> pd.DataFrame:
    """Two queries. The second has no relevant case at all."""
    return pd.DataFrame({
        "query_id": ["a"] * 4 + ["b"] * 2,
        "case_id": ["1", "2", "3", "4", "5", "6"],
        "query_number": [1] * 4 + [2] * 2,
        "query_text": "query", "case_text": "case", "same_labels": False,
        "rank_embeddings": [1, 2, 3, np.nan, 1, 2],
        "rank_tfidf": [np.nan, 1, np.nan, 2, 1, np.nan],
        "similarity": [0.9, 0.8, 0.6, np.nan, 0.5, 0.4],
        "relevant": [0, 1, 1, 1, 0, 0],
    })


def test_scores_by_hand():
    table = rm.score_system(make_judged(), "embeddings")
    first = table.loc["a"]
    assert first["mrr"] == 0.5
    assert first["precision@1"] == 0
    assert first["precision@3"] == pytest.approx(2 / 3)
    assert first["precision@5"] == pytest.approx(2 / 5)
    assert first["hit_rate@3"] == 1
    assert first["recall@3"] == pytest.approx(2 / 3)


def test_query_without_relevant_cases():
    table = rm.score_system(make_judged(), "embeddings")
    assert table.loc["b", "precision@5"] == 0
    assert np.isnan(table.loc["b", "recall@5"])
    means = rm.compare_systems(make_judged(), ["embeddings"])
    assert means.loc["recall@3", "embeddings"] == pytest.approx(2 / 3)


def test_unfinished_queries_are_left_out():
    pool = make_judged().drop(columns="relevant")
    judgments = make_judged()[["query_id", "case_id", "relevant"]].head(5)
    assert set(rm.load_judged_pool(pool, judgments)["query_id"]) == {"a"}


def test_similarity_table_and_failures():
    table = rm.precision_by_similarity(make_judged(), (0.4, 0.7))
    assert table.loc[0.7, "cases_kept"] == 2
    assert table.loc[0.7, "precision"] == 0.5
    failures = rm.list_failures(make_judged())
    assert failures["case_id"].tolist() == ["1", "5"]
