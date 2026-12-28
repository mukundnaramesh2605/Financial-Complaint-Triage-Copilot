"""Checks for chunking, search and the judging pool. No model download."""

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src import config
from src import retrieval as r

WORDS = ["fee", "card", "mortgage", "payment", "fraud", "loan", "refund"]


class FakeEncoder:
    """Counts a few known words instead of using a real model."""

    def encode(self, texts, **_):
        rows = [[t.lower().count(w) + 0.01 for w in WORDS] for t in texts]
        vectors = np.array(rows, dtype="float32")
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def make_cases() -> pd.DataFrame:
    """Build three made-up past cases."""
    return pd.DataFrame({
        "complaint_id": ["1", "2", "3"],
        "date_received": pd.to_datetime(["2024-01-01"] * 3),
        "product": ["Credit card", "Mortgage", "Credit card"],
        "issue": ["Fees", "Payment", "Fraud"],
        "sub_issue": ["a", "b", "c"],
        "company": ["A", "B", "C"],
        "relief": [1, 0, 0],
        "narrative": [
            "late fee on my card", "mortgage payment lost",
            "fraud on my loan",
        ],
    })


def make_search() -> r.SimilarCases:
    """Index the made-up cases."""
    cases, encoder = make_cases(), FakeEncoder()
    vectors = r.embed(encoder, cases["narrative"].tolist())
    return r.SimilarCases(r.build_index(vectors), cases, encoder)


def test_chunks_overlap_and_cover_everything():
    words = [f"w{i}" for i in range(400)]
    chunks = r.split_chunks(" ".join(words), size=180, overlap=30)
    assert [len(c.split()) for c in chunks] == [180, 180, 100]
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]
    assert set(" ".join(chunks).split()) == set(words)
    assert r.split_chunks("short text") == ["short text"]
    assert len(r.split_chunks(" ".join(words[:180]))) == 1


def test_masks_are_removed():
    text = "On XX/XX/2023 I called XXXX XXXX about it"
    assert r.strip_masks(text) == "On I called about it"


def test_search_returns_the_right_case():
    results = make_search().search("they added a fee to my card", k=2)
    assert results[0]["complaint_id"] == "1"
    assert results[0]["ref"] == "C1"
    assert results[0]["outcome"] == "Relief"


def test_weak_matches_are_left_out():
    assert make_search().search("refund", min_similarity=0.9) == []


def test_save_and_load(tmp_path, monkeypatch):
    for name in ("INDEX_FILE", "CASES_FILE", "INDEX_CARD_FILE"):
        monkeypatch.setattr(r, name, tmp_path / name)
    make_search().save({"cases": 3})
    loaded = r.SimilarCases.load(FakeEncoder())
    found = loaded.search("mortgage payment", k=1)
    assert found[0]["complaint_id"] == "2"


def make_pool() -> pd.DataFrame:
    """Pool two systems that agree on one of two results."""
    queries = make_cases().iloc[:2].assign(complaint_id=["8", "9"])
    systems = {
        "embeddings": np.array([[0, 1], [1, 2]]),
        "tfidf": np.array([[0, 2], [1, 0]]),
    }
    return r.make_pool(queries, make_cases(), systems)


def test_pool_merges_shared_results():
    pool = make_pool()
    assert len(pool) == 6
    shared = pool[(pool["query_id"] == "8") & (pool["case_id"] == "1")]
    assert shared[["rank_embeddings", "rank_tfidf"]].values.tolist() == [
        [1, 1]
    ]


def test_queries_are_spread_over_products():
    holdout = pd.DataFrame({
        "narrative": ["word " * 50] * 40,
        "product_group": ["Card"] * 30 + ["Mortgage"] * 10,
    })
    chosen = r.pick_queries(holdout, size=10)
    assert chosen["product_group"].value_counts().tolist() == [5, 5]


def press(app: AppTest, label: str) -> AppTest:
    """Click the button with this label."""
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception
    return app


def test_judging_app_keeps_and_edits_answers(tmp_path, monkeypatch):
    judged = tmp_path / "judged.csv"
    monkeypatch.setattr(config, "POOL_FILE", tmp_path / "pool.parquet")
    monkeypatch.setattr(config, "JUDGMENTS_FILE", judged)
    pool = make_pool()
    pool.to_parquet(tmp_path / "pool.parquet")
    first = pool[pool["query_number"] == 1]
    old = first[["query_id", "case_id"]].assign(relevant=[1, 0, 1], note="")
    old.iloc[:2].to_csv(judged, index=False)
    script = config.PROJECT_ROOT / "scripts" / "judge_app.py"

    def boxes() -> list:
        """Return the checkboxes in the order the cases are saved."""
        by_key = {box.key: box for box in app.checkbox}
        return [
            by_key[f"tick-{row.query_id}-{row.case_id}"]
            for row in first.itertuples()
        ]

    # A half-finished complaint opens first, with its saved ticks.
    app = AppTest.from_file(str(script)).run()
    assert [box.value for box in boxes()] == [True, False, False]
    boxes()[2].check()
    press(app, "Save and next")
    assert pd.read_csv(judged)["relevant"].tolist() == [1, 0, 1]

    # Go back, change one answer, and check nothing else moved.
    press(app, "Previous")
    assert [box.value for box in boxes()] == [True, False, True]
    boxes()[0].uncheck()
    press(app, "Save and next")
    assert pd.read_csv(judged)["relevant"].tolist() == [0, 0, 1]

    # Moving around without saving writes nothing.
    press(press(app, "Previous"), "Next")
    assert len(pd.read_csv(judged)) == 3
