"""Checks for the golden set and its scoring."""

import pytest

from scripts import golden_eval
from src import golden as g
from src.agent_eval import run_batch
from src.config import GOLDEN_FILE
from src.llm import MockLLM
from src.rules import TOPICS
from tests.test_tools import make_tools

GOLDEN = g.load_golden(GOLDEN_FILE)


@pytest.fixture(scope="module")
def tools():
    return make_tools()


@pytest.fixture
def runs(tools, tmp_path):
    return run_batch(
        g.make_complaints(GOLDEN), tools, MockLLM(), tmp_path / "runs"
    )


def test_golden_set_is_well_formed():
    cases = GOLDEN["cases"]
    assert len({case["id"] for case in cases}) == len(cases) == 20
    assert len(g.make_complaints(GOLDEN)) == 20
    for case in cases:
        assert set(case["expected"]) == {"topic", "amount", "urgent"}
        assert case["expected"]["topic"] in TOPICS
    assert sum(case["expected"]["urgent"] for case in cases) >= 5


def test_scoring_counts_only_urgent_cases_for_priority(runs):
    table = g.score_golden(GOLDEN, runs)
    summary = g.summarise(table, GOLDEN["limits"])
    assert summary.loc["urgent_gets_high_priority", "total"] == 5
    assert summary.loc["topic_found", "total"] == 20


def test_a_wrong_answer_is_reported(runs):
    case = GOLDEN["cases"][0]
    run = runs[g.make_key(case)].model_copy(deep=True)
    assert g.score_case(case, run)["amount_correct"]
    run.brief.amount = 99.0
    run.customer_reply += " We guarantee you will receive a refund."
    row = g.score_case(case, run)
    assert not row["amount_correct"] and not row["reply_is_safe"]


def test_changed_ml_scores_are_found(runs):
    table = g.score_golden(GOLDEN, runs)
    saved = table["score"].to_dict()
    assert g.find_changed_scores(table, saved) == []
    saved["late-fee"] += 0.01
    assert len(g.find_changed_scores(table, saved)) == 1


def test_an_edited_complaint_runs_again():
    case = dict(GOLDEN["cases"][0])
    old = g.make_key(case)
    case["narrative"] += " One more sentence."
    assert g.make_key(case) != old


def test_script_saves_scores_then_compares(
    tools, tmp_path, monkeypatch, capsys
):
    scores = tmp_path / "scores.json"
    monkeypatch.setattr(golden_eval, "DATA_DIR", tmp_path)
    monkeypatch.setattr(golden_eval, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(golden_eval, "GOLDEN_SCORES_FILE", scores)
    monkeypatch.setattr(golden_eval, "get_llm", MockLLM)
    monkeypatch.setattr(golden_eval.Tools, "load", lambda: tools)
    monkeypatch.setattr("sys.argv", ["golden_eval.py"])
    for expected in ("ML scores saved", "PASS  ML scores are unchanged"):
        try:
            golden_eval.main()
        except SystemExit:
            pass  # The mock may miss a limit. That is not tested here.
        assert expected in capsys.readouterr().out
    assert (tmp_path / "golden_results_mock.json").exists()
