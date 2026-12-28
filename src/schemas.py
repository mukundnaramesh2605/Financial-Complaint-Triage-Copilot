"""Data shapes shared by the agents and the API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from src.rules import TOPICS


class Complaint(BaseModel):
    """One incoming complaint. Only the narrative is required."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    narrative: str = Field(min_length=20, max_length=50_000)
    product: str = "Unknown"
    issue: str = "Unknown"
    company: str = "Unknown"
    tags: str = "None"
    date_received: date = Field(default_factory=date.today)


class Extraction(BaseModel):
    """What the LLM may read out of a complaint. Nothing else is allowed."""

    model_config = ConfigDict(extra="forbid")

    topics: list[Literal[TOPICS]] = Field(min_length=1, max_length=3)
    amount: float | None = Field(ge=0)
    urgent: StrictBool
    summary: str = Field(min_length=10, max_length=400)


class TraceStep(BaseModel):
    """One line of the agent trace."""

    agent: Literal["triage", "draft"]
    step: str
    status: Literal["ok", "retry", "fallback", "error"]
    detail: str
    milliseconds: int


class SimilarCase(BaseModel):
    """A past complaint returned by the search."""

    ref: str
    complaint_id: str
    date_received: str
    product: str
    issue: str
    outcome: Literal["Relief", "No relief"]
    similarity: float
    excerpt: str


class Prediction(BaseModel):
    """Output of the relief model."""

    relief_probability: float
    cutoff: float
    above_cutoff: bool


class Brief(BaseModel):
    """What the Triage Agent hands to a reviewer."""

    topics: list[str]
    amount: float | None
    urgent: bool
    summary: str
    extraction_source: Literal["llm", "fallback"]
    relief_probability: float
    cutoff: float
    priority: Literal["High", "Normal"]
    priority_reasons: list[str]
    similar_cases: list[SimilarCase]
    precedent: str
    trace: list[TraceStep]


class DraftReply(BaseModel):
    """What the Draft Agent returns. Nothing is sent to the customer."""

    brief: Brief
    reply: str
    approved: bool
    attempts: int
    used_template: bool
    problems: list[str]
    trace: list[TraceStep]
