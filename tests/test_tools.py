"""Runs both agents with a real small model and a real FAISS index."""

import subprocess
import sys

from src import model as m
from src.agents import DraftAgent, TriageAgent
from src.config import PROJECT_ROOT
from src.llm import MockLLM
from src.schemas import Complaint
from src.tools import Tools
from tests.test_model import make_training_data
from tests.test_retrieval import make_search


def make_tools() -> Tools:
    """Train a small model on made-up data and index three cases."""
    data = make_training_data()
    model = m.make_model("LogReg, all features").fit(data, data["relief"])
    return Tools(model, {"cutoff": 0.3}, make_search())


def test_agents_with_real_tools():
    tools = make_tools()
    fee = Complaint(
        narrative="They charged a late fee on my card and refused to help",
        product="Credit card", issue="Fees or interest",
    )
    mortgage = Complaint(
        narrative="My mortgage payment was lost by the servicer again",
        product="Mortgage", issue="Payment",
    )
    fee_brief = TriageAgent(tools, MockLLM()).run(fee)
    mortgage_brief = TriageAgent(tools, MockLLM()).run(mortgage)
    assert fee_brief.relief_probability > mortgage_brief.relief_probability
    assert (fee_brief.priority, mortgage_brief.priority) == ("High", "Normal")
    assert fee_brief.similar_cases[0].complaint_id == "1"
    assert DraftAgent(MockLLM()).run(fee, fee_brief).approved


def test_the_api_path_never_loads_lightgbm():
    """The served model is Logistic Regression, so LightGBM stays out."""
    code = "import sys, src.tools; sys.exit('lightgbm' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, check=False
    )
    assert result.returncode == 0
