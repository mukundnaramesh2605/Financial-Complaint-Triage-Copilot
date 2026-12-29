"""Data shapes shared by the agents and the API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from src.config import MIN_SIMILARITY, TOP_K
from src.rules import TOPICS


# Shown on the /docs page, so "Try it out" works without typing.
EXAMPLE = {
    "narrative": (
        "My credit card company charged me a $35.00 late fee even though I "
        "paid on time. I called customer service twice and they refused to "
        "remove it."
    ),
    "product": "Credit card",
    "issue": "Fees or interest",
}


class Complaint(BaseModel):
    """One incoming complaint. Only the narrative is required."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={"examples": [EXAMPLE]},
    )

    narrative: str = Field(
        min_length=20, max_length=50_000,
        description="The complaint in the consumer's own words",
    )
    product: str = Field("Unknown", description="CFPB product name")
    issue: str = Field("Unknown", description="CFPB issue name")
    company: str = Field("Unknown", description="CFPB company name")
    tags: str = Field(
        "None", description="Older American, Servicemember, or both"
    )
    date_received: date = Field(
        default_factory=date.today, description="Today if left out"
    )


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
    reply: str  # for the reviewer, may cite cases such as [C1]
    customer_reply: str = ""  # no case references; empty in older runs
    approved: bool
    attempts: int
    used_template: bool
    problems: list[str]
    trace: list[TraceStep]


class SimilarRequest(Complaint):
    """A complaint plus optional search settings."""

    k: int = Field(default=TOP_K, ge=1, le=10)
    min_similarity: float = Field(default=MIN_SIMILARITY, ge=0, le=1)


class PredictReply(Prediction):
    """Score plus the band it falls in. Urgent words are not checked here."""

    band: Literal["High", "Normal"]


class SimilarReply(BaseModel):
    """Search results."""

    cases: list[SimilarCase]


class Health(BaseModel):
    """What is loaded and which LLM is in use."""

    status: Literal["ok", "degraded", "unavailable"]
    model: str | None
    cases_indexed: int
    llm: str
    problems: list[str]


class FieldProblem(BaseModel):
    """One thing wrong with the input. The complaint is never repeated."""

    field: str
    problem: str


class BadInput(BaseModel):
    """Body of a 422 reply."""

    detail: list[FieldProblem]


class NotReady(BaseModel):
    """Body of a 503 reply."""

    detail: str
