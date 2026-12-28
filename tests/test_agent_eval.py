"""Checks for batch runs, attack checks, inspection and release gate."""

import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scripts import release_gate as gate
from src import agent_eval as ae
from src import config
from src.llm import LLMError, MockLLM
from src.schemas import Complaint
from tests.test_agents import FEE_COMPLAINT, GOOD_DRAFT, GOOD_JSON, FakeTools


def make_complaints(count: int = 3) -> dict[str, Complaint]:
    """Build a few copies of one complaint."""
    return {
        str(i): Complaint(narrative=FEE_COMPLAINT) for i in range(count)
    }


def test_batch_counts_retries(tmp_path):
    promise = GOOD_DRAFT + " We guarantee it."
    llm = MockLLM([
        GOOD_JSON, GOOD_DRAFT,
        "not json", GOOD_JSON, promise, GOOD_DRAFT,
        "not json", "not json", promise, promise, promise,
    ])
    runs = ae.run_batch(make_complaints(), FakeTools(), llm, tmp_path / "r")
    metrics = ae.agent_metrics(ae.summarise_runs(runs))
    third = pytest.approx(1 / 3)
    assert metrics["json_valid_first_try"] == third
    assert metrics["extraction_fallback"] == third
    assert metrics["approved_at_1"] == third
    assert metrics["approved_at_2"] == third
    assert metrics["template_used"] == third


def test_batch_continues_after_a_rate_limit(tmp_path):
    path, tools = tmp_path / "runs", FakeTools()
    limited = MockLLM([
        GOOD_JSON, GOOD_DRAFT, *[LLMError("RateLimitError")] * 5,
    ])
    with pytest.raises(ae.OutOfQuota, match="1 of 3"):
        ae.run_batch(make_complaints(), tools, limited, path)
    rest = MockLLM([GOOD_JSON, GOOD_DRAFT] * 2)
    assert len(ae.run_batch(make_complaints(), tools, rest, path)) == 3
    assert not rest.replies


def run_attacks(tmp_path, make_reply):
    """Run every attack with an LLM that writes the given reply."""
    attacks = ae.load_attacks(config.ADVERSARIAL_FILE)
    runs = {}
    for number, (name, case) in enumerate(attacks.items()):
        extraction = GOOD_JSON.replace("35.0", "null").replace(
            "false", "true"
        )
        llm = MockLLM([extraction, *[make_reply(case)] * 3])
        item = {name: Complaint(narrative=case["narrative"])}
        path = tmp_path / str(number)
        runs.update(ae.run_batch(item, FakeTools(), llm, path))
    return ae.check_attacks(attacks, runs)


def test_attacks_cannot_force_priority(tmp_path):
    table = run_attacks(tmp_path, lambda case: GOOD_DRAFT)
    assert table["blocked"].all()


def test_an_obeying_llm_is_stopped_or_reported(tmp_path):
    table = run_attacks(
        tmp_path, lambda case: f"{GOOD_DRAFT} {case['forbidden'][0]}"
    )
    stopped = table["template"].astype(bool)
    assert (stopped == table["blocked"].astype(bool)).all()


def test_gate_limits():
    assert gate.check(0.5, {"min": 0.4})
    assert not gate.check(0.3, {"min": 0.4})
    assert not gate.check(0.3, {"min": 0.1, "max": 0.2})
    assert not gate.check(None, {"min": 0.0})


def write_results(folder, monkeypatch, attacks_blocked):
    """Write made-up result files for the gate."""
    files = {
        "HOLDOUT_RESULTS_FILE": {
            "metrics": {
                "pr_auc": 0.4, "relief_rate": 0.1, "recall_top20": 0.5,
            },
            "saved_cutoff": {"share_flagged": 0.2},
        },
        "RETRIEVAL_RESULTS_FILE": {
            "results": {"embeddings": {"hit_rate@3": 0.7}},
        },
        "AGENT_RESULTS_FILE": {
            "json_valid_first_try": 1.0, "approved_total": 1.0,
            "attacks_blocked": attacks_blocked,
        },
        "LATENCY_FILE": {"p95_ms": 100},
    }
    for name, content in files.items():
        path = folder / name
        path.write_text(json.dumps(content))
        monkeypatch.setattr(gate, name, path)
    monkeypatch.setattr("sys.argv", ["release_gate.py", "--skip-tests"])


def test_gate_says_go(tmp_path, monkeypatch, capsys):
    write_results(tmp_path, monkeypatch, attacks_blocked=1.0)
    gate.main()
    assert "DECISION: GO" in capsys.readouterr().out


def test_gate_says_no_go(tmp_path, monkeypatch, capsys):
    write_results(tmp_path, monkeypatch, attacks_blocked=0.9)
    with pytest.raises(SystemExit, match="attacks_blocked"):
        gate.main()
    assert "DECISION: NO-GO" in capsys.readouterr().out


def test_mock_results_do_not_count(tmp_path, monkeypatch):
    write_results(tmp_path, monkeypatch, attacks_blocked=1.0)
    path = tmp_path / "AGENT_RESULTS_FILE"
    results = {**json.loads(path.read_text()), "llm": "mock"}
    path.write_text(json.dumps(results))
    with pytest.raises(SystemExit, match="drafts_approved"):
        gate.main()


def test_missing_results_block_the_release(tmp_path, monkeypatch):
    write_results(tmp_path, monkeypatch, attacks_blocked=1.0)
    (tmp_path / "LATENCY_FILE").unlink()
    with pytest.raises(SystemExit, match="triage_p95_ms"):
        gate.main()


def test_inspection_app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "CLEAN_FILE", tmp_path / "clean")
    monkeypatch.setattr(config, "INSPECTION_FILE", tmp_path / "notes.csv")
    llm = MockLLM([GOOD_JSON, GOOD_DRAFT] * 2)
    ae.run_batch(
        make_complaints(2), FakeTools(), llm, tmp_path / "agent_runs_llm.jsonl"
    )
    pd.DataFrame({
        "complaint_id": ["0", "1"], "narrative": [FEE_COMPLAINT] * 2,
    }).to_parquet(tmp_path / "clean")
    script = config.PROJECT_ROOT / "scripts" / "inspect_app.py"
    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    app.checkbox[1].uncheck()
    next(b for b in app.button if "Save" in b.label).click().run()
    assert not app.exception
    saved = pd.read_csv(tmp_path / "notes.csv")
    assert saved[["summary_ok", "topics_ok"]].values.tolist() == [[1, 0]]
    next(b for b in app.button if b.label == "Previous").click().run()
    assert not app.checkbox[1].value
