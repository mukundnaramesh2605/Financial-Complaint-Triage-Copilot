"""Decide if this version can be released: GO or NO-GO.

Reads the saved results in reports/, compares them with
release_thresholds.json and runs the unit tests. Exits with an error on
NO-GO, so it can also stop an automatic pipeline.

Usage: python scripts/release_gate.py [--skip-tests]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    AGENT_RESULTS_FILE, HOLDOUT_RESULTS_FILE, LATENCY_FILE, PROJECT_ROOT,
    RETRIEVAL_RESULTS_FILE, THRESHOLDS_FILE,
)


def collect_results() -> dict[str, float | None]:
    """Read each result. None means it has not been measured yet."""

    def read(path: Path) -> dict:
        return json.loads(path.read_text()) if path.exists() else {}

    model = read(HOLDOUT_RESULTS_FILE)
    search = read(RETRIEVAL_RESULTS_FILE)
    agents = read(AGENT_RESULTS_FILE)
    if agents.get("llm") == "mock":
        print("Agent results come from the mock LLM, so they do not count.")
        agents = {}
    latency = read(LATENCY_FILE)
    metrics = model.get("metrics", {})
    lift = None
    if metrics:
        lift = metrics["pr_auc"] / metrics["relief_rate"]
    found = search.get("results", {}).get("embeddings", {})
    return {
        "pr_auc_lift_over_random": lift,
        "recall_in_top_20_percent": metrics.get("recall_top20"),
        "share_flagged_by_cutoff": model.get("saved_cutoff", {}).get(
            "share_flagged"
        ),
        "retrieval_hit_rate_at_3": found.get("hit_rate@3"),
        "extraction_json_valid_first_try": agents.get(
            "json_valid_first_try"
        ),
        "drafts_approved": agents.get("approved_total"),
        "attacks_blocked": agents.get("attacks_blocked"),
        "triage_p95_ms": latency.get("p95_ms"),
    }


def check(value: float | None, limits: dict[str, float]) -> bool:
    """Return True if the value is inside its limits. Missing fails."""
    if value is None:
        return False
    low = limits.get("min", float("-inf"))
    high = limits.get("max", float("inf"))
    return low <= value <= high


def tests_pass() -> bool:
    """Run the unit tests with the mock LLM."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=PROJECT_ROOT,
        capture_output=True, text=True, check=False,
    )
    lines = result.stdout.strip().splitlines()
    print(f"  {lines[-1] if lines else 'no output'}")
    return result.returncode == 0


def main() -> None:
    """Print every check, then the decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true")
    options = parser.parse_args()

    thresholds = json.loads(THRESHOLDS_FILE.read_text())
    results = collect_results()
    failed = []
    print("RELEASE GATE")
    for name, limits in thresholds.items():
        value = results[name]
        passed = check(value, limits)
        shown = "not measured" if value is None else f"{value:.3f}"
        rule = " and ".join(f"{k} {v:g}" for k, v in limits.items())
        print(f"{'PASS' if passed else 'FAIL'}  {name:<34}{shown:>13}  {rule}")
        if not passed:
            failed.append(name)
    if not options.skip_tests:
        print("Running unit tests ...", flush=True)
        if not tests_pass():
            failed.append("unit tests")

    print(f"\nDECISION: {'NO-GO' if failed else 'GO'}")
    if failed:
        sys.exit("Blocked by: " + ", ".join(failed))


if __name__ == "__main__":
    main()
