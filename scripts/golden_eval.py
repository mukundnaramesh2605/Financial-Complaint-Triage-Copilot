"""Run the golden set through both agents and compare with the labels.

The LLM comes from .env. With a real LLM, finished cases are saved, so a
stopped run continues later. Exits with an error if a limit is missed.

Usage: python scripts/golden_eval.py [--show] [--fresh] [--pause 20]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent_eval import OutOfQuota, run_batch  # noqa: E402
from src.config import (  # noqa: E402
    DATA_DIR, GOLDEN_FILE, GOLDEN_SCORES_FILE, REPORT_DIR,
)
from src.golden import (  # noqa: E402
    find_changed_scores, find_mistakes, load_golden, make_complaints,
    score_golden, summarise,
)
from src.llm import get_llm  # noqa: E402
from src.tools import Tools  # noqa: E402


def show_labels(golden: dict) -> None:
    """Print every case with its expected answers, for review."""
    for number, case in enumerate(golden["cases"], start=1):
        expected = case["expected"]
        print(f"\n{number}. {case['id']}  ({case['group']})")
        print(f"   {case['narrative']}")
        print(f"   topic: {expected['topic']} | amount: {expected['amount']}"
              f" | urgent: {expected['urgent']}")


def check_scores(table) -> bool:
    """Save the ML scores on the first run. Later runs must match them."""
    if not GOLDEN_SCORES_FILE.exists():
        scores = {key: float(value) for key, value in table["score"].items()}
        GOLDEN_SCORES_FILE.write_text(json.dumps(scores, indent=2) + "\n")
        print("ML scores saved. Later runs must match them.")
        return True
    changed = find_changed_scores(
        table, json.loads(GOLDEN_SCORES_FILE.read_text())
    )
    print(f"{'FAIL' if changed else 'PASS'}  ML scores are unchanged")
    for line in changed:
        print(f"      {line}")
    return not changed


def main() -> None:
    """Run, compare, print and save."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--pause", type=float, default=20)
    options = parser.parse_args()

    golden = load_golden(GOLDEN_FILE)
    if options.show:
        show_labels(golden)
        return

    llm = get_llm()
    real = llm.name != "mock"
    kind = "llm" if real else "mock"
    path = DATA_DIR / f"golden_runs_{kind}.jsonl"
    if path.exists() and (options.fresh or not real):
        path.write_text("")
    print(f"LLM in use: {llm.name}")
    try:
        runs = run_batch(
            make_complaints(golden), Tools.load(), llm, path,
            options.pause if real else 0,
        )
    except OutOfQuota:
        sys.exit("Rate limit reached. Finished cases are saved. "
                 "Run the same command later to continue.")

    table = score_golden(golden, runs)
    summary = summarise(table, golden["limits"])
    print("\nGOLDEN SET")
    for name, row in summary.iterrows():
        print(f"{'PASS' if row['passed'] else 'FAIL'}  {name:<28}"
              f"{row['correct']:>3} of {row['total']:<3}"
              f" needs {row['limit']:.0%}")
    scores_ok = check_scores(table)
    mistakes = find_mistakes(table, golden["limits"])
    if mistakes:
        print("\nWrong answers:")
        print("\n".join(f"  {line}" for line in mistakes))
    if not golden["reviewed_by"]:
        print("\nNOTE: no person has approved the labels yet. Run with "
              "--show, check each one, then fill in reviewed_by.")

    result = {
        "llm": llm.name, "reviewed_by": golden["reviewed_by"],
        "checks": summary[["correct", "total", "share"]].to_dict("index"),
        "wrong_answers": mistakes,
    }
    (REPORT_DIR / f"golden_results_{kind}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    if not (summary["passed"].all() and scores_ok):
        sys.exit("\nGolden set: FAIL")
    print("\nGolden set: PASS")


if __name__ == "__main__":
    main()
