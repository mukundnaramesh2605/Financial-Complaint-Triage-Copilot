"""Judge retrieved cases, one new complaint per screen.

Tick the relevant cases, then save. Use Previous and Next to check or
change earlier answers.

Usage: streamlit run scripts/judge_app.py
"""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import JUDGMENTS_FILE, POOL_FILE  # noqa: E402

COLUMNS = ["query_id", "case_id", "relevant", "note"]
ENOUGH = 20
# Keeps the new complaint in view while the past cases scroll. When
# printing, lets the page grow, or Streamlit cuts it after one page.
PAGE_STYLE = """<style>
[data-testid="stColumn"]:has(.st-key-query) {
  position: sticky; top: 4.5rem; align-self: flex-start;
  max-height: calc(100vh - 5rem); overflow-y: auto;
}
@media print {
  html, body, #root, .stApp, .stApp * {
    height: auto !important; max-height: none !important;
    overflow: visible !important;
  }
  .stApp, [data-testid="stColumn"], [data-testid="stMain"],
  [data-testid="stAppViewContainer"] {
    position: static !important; display: block !important;
  }
}
</style>"""


def load_judgments() -> dict[tuple[str, str], tuple[int, str]]:
    """Read saved answers as {(query, case): (relevant, note)}."""
    if not JUDGMENTS_FILE.exists():
        return {}
    text = {"query_id": str, "case_id": str, "note": str}
    table = pd.read_csv(JUDGMENTS_FILE, dtype=text, keep_default_na=False)
    return {
        (row.query_id, row.case_id): (int(row.relevant), row.note)
        for row in table.itertuples()
    }


def save(answers: dict[tuple[str, str], tuple[int, str]]) -> None:
    """Write every answer. The old file is replaced only once complete."""
    rows = [(*pair, *answer) for pair, answer in answers.items()]
    JUDGMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    draft = JUDGMENTS_FILE.with_suffix(".tmp")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(draft, index=False)
    draft.replace(JUDGMENTS_FILE)


def show(text: str) -> None:
    """Show a complaint in full, with no inner scrolling."""
    st.html(
        '<div style="line-height:1.6; white-space:pre-wrap; '
        f'overflow-wrap:anywhere">{html.escape(text)}</div>'
    )


def go_to(position: int) -> None:
    """Move to another complaint."""
    st.session_state.position = position


st.set_page_config(page_title="Judge similar cases", layout="wide")
st.html(PAGE_STYLE)
pool = pd.read_parquet(POOL_FILE)
answers = load_judgments()
queries = pool["query_id"].drop_duplicates().tolist()
cases_of = {
    query: pool.loc[pool["query_id"] == query, "case_id"].tolist()
    for query in queries
}
finished = [
    all((query, case) in answers for case in cases_of[query])
    for query in queries
]
total, last = len(queries), len(queries) - 1
if "position" not in st.session_state:
    # Start at the first complaint that is not finished.
    go_to(finished.index(False) if False in finished else 0)
position = st.session_state.position
query_id = queries[position]
cases = pool[pool["query_id"] == query_id]

st.progress(
    sum(finished) / total, f"{sum(finished)} of {total} complaints finished"
)
if sum(finished) == total:
    st.success("All judged. You can close this app or review your answers.")
elif sum(finished) >= ENOUGH:
    st.success("That is enough to stop, or carry on to 30.")

back, forward, resume = st.columns(3)
back.button(
    "Previous", on_click=go_to, args=(position - 1,),
    disabled=position == 0, width="stretch",
)
forward.button(
    "Next", on_click=go_to, args=(position + 1,),
    disabled=position == last, width="stretch",
)
resume.button(
    "Go to first unfinished", on_click=go_to,
    args=(finished.index(False) if False in finished else position,),
    disabled=False not in finished, width="stretch",
)

left, right = st.columns([2, 5], gap="large")
with left, st.container(key="query"):
    state = "saved" if finished[position] else "not finished"
    st.subheader(f"Complaint {position + 1} ({state})")
    show(cases["query_text"].iloc[0])
    st.info(
        "Tick a past case only if it has the same core problem. "
        "Changes count only after you save."
    )

with right, st.form(f"form-{query_id}"):
    ticks = {}
    grid = st.columns(2)
    for number, case in enumerate(cases.itertuples(), start=1):
        saved, _ = answers.get((query_id, case.case_id), (0, ""))
        with grid[(number - 1) % 2], st.container(border=True):
            ticks[case.case_id] = st.checkbox(
                f"Case {number}: same problem", value=bool(saved),
                key=f"tick-{query_id}-{case.case_id}",
            )
            show(case.case_text)
    if st.form_submit_button("Save and next", type="primary", width="stretch"):
        for case_id, ticked in ticks.items():
            _, note = answers.get((query_id, case_id), (0, ""))
            answers[(query_id, case_id)] = (int(ticked), note)
        save(answers)
        go_to(min(position + 1, last))
        st.rerun()
