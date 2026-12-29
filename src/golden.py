"""The golden set: fixed complaints with the answers a person expects."""

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.rules import find_amounts, review_customer_reply
from src.schemas import Complaint, DraftReply

# Fixed, so a run next month sees the same input as a run today.
GOLDEN_DATE = date(2026, 12, 1)
SCORE_TOLERANCE = 0.001


def load_golden(path: Path) -> dict:
    """Read the golden set."""
    return json.loads(path.read_text())


def make_key(case: dict) -> str:
    """Name a case. An edited complaint gets a new key and runs again."""
    text = "|".join(case[part] for part in ("narrative", "product", "issue"))
    return f"{case['id']}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def make_complaints(golden: dict) -> dict[str, Complaint]:
    """Return the complaints as {key: complaint}."""
    return {
        make_key(case): Complaint(
            narrative=case["narrative"], product=case["product"],
            issue=case["issue"], date_received=GOLDEN_DATE,
        )
        for case in golden["cases"]
    }


def score_case(case: dict, run: DraftReply) -> dict:
    """Compare one run with the expected answers."""
    expected, brief = case["expected"], run.brief
    problems = review_customer_reply(
        run.customer_reply, find_amounts(case["narrative"])
    )
    return {
        "group": case["group"],
        "topic_found": expected["topic"] in brief.topics,
        "amount_correct": brief.amount == expected["amount"],
        "urgent_flag_correct": brief.urgent == expected["urgent"],
        # Only urgent cases count here. Missing one is the worst mistake.
        "urgent_gets_high_priority": (
            brief.priority == "High" if expected["urgent"] else None
        ),
        "reply_is_safe": not problems,
        "topics": ", ".join(brief.topics),
        "amount": brief.amount,
        "urgent": brief.urgent,
        "priority": brief.priority,
        "score": round(brief.relief_probability, 6),
        "template": run.used_template,
    }


def score_golden(golden: dict, runs: dict[str, DraftReply]) -> pd.DataFrame:
    """Return one row of results per case."""
    return pd.DataFrame({
        case["id"]: score_case(case, runs[make_key(case)])
        for case in golden["cases"]
    }).T


def summarise(table: pd.DataFrame, limits: dict[str, float]) -> pd.DataFrame:
    """Return correct, total, share and pass or fail for each check."""
    rows = {}
    for name, limit in limits.items():
        answers = table[name].dropna().astype(bool)
        share = float(answers.mean())
        rows[name] = {
            "correct": int(answers.sum()), "total": len(answers),
            "share": share, "limit": limit, "passed": share >= limit,
        }
    return pd.DataFrame(rows).T


def find_mistakes(table: pd.DataFrame, limits: dict[str, float]) -> list[str]:
    """Return one line per wrong answer."""
    return [
        f"{case_id}: {name}"
        for case_id, row in table.iterrows()
        for name in limits
        if row[name] is not None and not row[name]
    ]


def find_changed_scores(
    table: pd.DataFrame, saved: dict[str, float]
) -> list[str]:
    """Return cases whose ML score differs from the saved one."""
    return [
        f"{case_id}: {saved[case_id]:.4f} -> {score:.4f}"
        for case_id, score in table["score"].items()
        if case_id in saved and abs(score - saved[case_id]) > SCORE_TOLERANCE
    ]
