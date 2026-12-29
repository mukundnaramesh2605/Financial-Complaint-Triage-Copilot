"""Check all five endpoints of a running system and time /triage.

Usage: python scripts/smoke_test.py [--url http://localhost:8000] [--runs 50]

Timing needs the mock LLM. With a real one, 50 runs would use up the daily
limit and measure the provider's queue, not this system.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from src.config import LATENCY_FILE  # noqa: E402

COMPLAINT = {
    "narrative": "My bank charged a $35.00 late fee although I paid on time "
    "and the agent refused to remove it.",
    "product": "Credit card", "issue": "Fees or interest",
}
EXPECTED = {
    "/predict": "relief_probability", "/similar": "cases",
    "/triage": "priority", "/draft": "approved",
}


def check(name: str, passed: bool) -> bool:
    """Print one result line."""
    print(f"{'PASS' if passed else 'FAIL'}  {name}")
    return passed


def main() -> None:
    """Run every check. Exit with an error if one fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--runs", type=int, default=50)
    options = parser.parse_args()

    with httpx.Client(base_url=options.url, timeout=120) as client:
        try:
            health = client.get("/health").json()
        except httpx.HTTPError:
            sys.exit(f"FAIL  no API at {options.url}")
        results = [check("/health is ok", health["status"] == "ok")]
        for path, key in EXPECTED.items():
            reply = client.post(path, json=COMPLAINT)
            passed = reply.status_code == 200 and key in reply.json()
            results.append(check(f"{path} returns {key}", passed))
        empty = client.post("/triage", json={"narrative": ""})
        results.append(check("Empty text gives 422", empty.status_code == 422))
        if not all(results):
            sys.exit(1)
        if health["llm"] != "mock":
            print(f"SKIP  timing, because the LLM is {health['llm']}. "
                  "The saved mock result is kept.")
            return

        # Different lengths, because longer text takes longer to embed.
        times = []
        for run in range(options.runs):
            text = " ".join([COMPLAINT["narrative"]] * (1 + run % 20))
            started = time.perf_counter()
            client.post("/triage", json={**COMPLAINT, "narrative": text})
            times.append((time.perf_counter() - started) * 1000)
    times.sort()
    report = {
        "endpoint": "/triage", "llm": health["llm"], "runs": len(times),
        "median_ms": round(times[len(times) // 2]),
        "p95_ms": round(times[max(int(len(times) * 0.95) - 1, 0)]),
        "max_ms": round(times[-1]),
    }
    LATENCY_FILE.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
