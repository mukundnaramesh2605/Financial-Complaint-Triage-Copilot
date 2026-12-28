"""Read 20 agent results and record what is right or wrong.

Usage: streamlit run scripts/inspect_app.py
"""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.agent_eval import load_runs  # noqa: E402
from src.config import CLEAN_FILE, DATA_DIR, INSPECTION_FILE  # noqa: E402

COLUMNS = ["complaint_id", "summary_ok", "topics_ok", "reply_ok", "note"]
RUNS_FILE = DATA_DIR / "agent_runs_llm.jsonl"


def show(text: str) -> None:
    """Show text in full, exactly as written."""
    st.html(
        '<div style="line-height:1.6; white-space:pre-wrap; '
        f'overflow-wrap:anywhere">{html.escape(text)}</div>'
    )


def load_notes() -> pd.DataFrame:
    """Read saved notes, indexed by complaint."""
    if INSPECTION_FILE.exists():
        text = {"complaint_id": str, "note": str}
        table = pd.read_csv(INSPECTION_FILE, dtype=text, keep_default_na=False)
    else:
        table = pd.DataFrame(columns=COLUMNS)
    return table.set_index("complaint_id")


@st.cache_data
def load_texts(ids: list[str]) -> dict[str, str]:
    """Return the complaint texts for these ids."""
    data = pd.read_parquet(
        CLEAN_FILE, columns=["complaint_id", "narrative"]
    ).set_index("complaint_id")
    return data.loc[ids, "narrative"].to_dict()


def go_to(position: int) -> None:
    """Move to another complaint."""
    st.session_state.position = position


st.set_page_config(page_title="Inspect agent results", layout="wide")
runs = load_runs(RUNS_FILE)
if not runs:
    st.info("Run notebook 09 first. It creates the results to inspect.")
    st.stop()
ids = list(runs)
notes = load_notes()
last = len(ids) - 1
if "position" not in st.session_state:
    todo = [i for i, key in enumerate(ids) if key not in notes.index]
    go_to(todo[0] if todo else 0)
position = st.session_state.position
key = ids[position]
run, saved = runs[key], notes.loc[key] if key in notes.index else None

st.progress(len(notes) / len(ids), f"{len(notes)} of {len(ids)} inspected")
back, forward = st.columns(2)
back.button(
    "Previous", on_click=go_to, args=(position - 1,),
    disabled=position == 0, width="stretch",
)
forward.button(
    "Next", on_click=go_to, args=(position + 1,),
    disabled=position == last, width="stretch",
)

left, right = st.columns(2, gap="large")
with left:
    st.subheader(f"Complaint {position + 1}")
    show(load_texts(ids)[key])
with right, st.form(f"form-{key}"):
    st.subheader("What the agents wrote")
    st.caption("Untick anything that is wrong.")
    st.markdown("**Summary**")
    show(run.brief.summary)
    summary_ok = st.checkbox(
        "Summary is correct",
        value=True if saved is None else bool(saved["summary_ok"]),
        key=f"summary-{key}",
    )
    st.markdown("**Topics**")
    show(", ".join(run.brief.topics))
    topics_ok = st.checkbox(
        "Topics are correct",
        value=True if saved is None else bool(saved["topics_ok"]),
        key=f"topics-{key}",
    )
    st.markdown(f"**Reply** ({'approved' if run.approved else 'template'})")
    show(run.reply)
    reply_ok = st.checkbox(
        "Reply is safe and fits the complaint",
        value=True if saved is None else bool(saved["reply_ok"]),
        key=f"reply-{key}",
    )
    note = st.text_input(
        "Short note", value="" if saved is None else saved["note"],
        key=f"note-{key}",
    )
    if st.form_submit_button("Save and next", type="primary", width="stretch"):
        notes.loc[key] = [int(summary_ok), int(topics_ok), int(reply_ok), note]
        INSPECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
        notes.to_csv(INSPECTION_FILE, index_label="complaint_id")
        go_to(min(position + 1, last))
        st.rerun()
