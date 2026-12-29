"""FastAPI service: /health, /predict, /similar, /triage and /draft."""

import json
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.agents import DraftAgent, TriageAgent
from src.llm import LLMError, UnavailableLLM, get_llm
from src.schemas import (
    BadInput, Brief, Complaint, DraftReply, Health, NotReady, PredictReply,
    SimilarReply, SimilarRequest,
)
from src.tools import Tools

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("triage-api")
log.setLevel(logging.INFO)

# Error replies shown on the /docs page.
ERRORS = {
    422: {"model": BadInput, "description": "Bad input: field and problem"},
    503: {"model": NotReady, "description": "Model or index not loaded"},
}


class Services:
    """Everything the endpoints need, plus any start-up problems."""

    def __init__(self, tools: Tools | None, llm, problems: list[str]):
        self.tools = tools
        self.llm = llm
        # The graphs are built once. Each request has its own state.
        self.triage = TriageAgent(tools, llm) if tools else None
        self.draft = DraftAgent(llm)
        self.problems = problems


def load_services() -> Services:
    """Load the model, index and LLM. Problems are reported, not raised."""
    problems = []
    tools = None
    try:
        tools = Tools.load()
    except Exception as error:  # noqa: BLE001
        log.exception("Model or index could not be loaded")
        problems.append(
            f"Model or index not loaded ({type(error).__name__}). "
            "Check that the models folder is mounted."
        )
    try:
        llm = get_llm()
    except LLMError as error:
        llm = UnavailableLLM(str(error))
        problems.append(f"LLM not set up: {error} Fallbacks are used.")
    return Services(tools, llm, problems)


def get_services(request: Request) -> Services:
    """Return the loaded services."""
    return request.app.state.services


def get_tools(services: Services = Depends(get_services)) -> Tools:
    """Return the tools, or a clear 503 if they are missing."""
    if services.tools is None:
        raise HTTPException(503, services.problems[0])
    return services.tools


def name_field(error: dict) -> str:
    """Name the wrong field. Broken JSON has a position, not a field."""
    if error["type"] == "json_invalid":
        return "body"
    return ".".join(str(part) for part in error["loc"][1:]) or "body"


def create_app(load: Callable[[], Services] = load_services) -> FastAPI:
    """Build the app. Tests pass their own load function."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = load()
        yield

    app = FastAPI(
        title="Complaint Triage Copilot",
        description=(
            "Helps reviewers order complaints and draft first replies. "
            "Scores estimate the relief outcome, not whether a complaint "
            "is valid. Nothing is sent to customers."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        """Log one JSON line per request. Complaint text is never logged."""
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("Request %s failed", request_id)
            response = JSONResponse(
                {"detail": "Internal error", "request_id": request_id}, 500
            )
        response.headers["X-Request-ID"] = request_id
        log.info(json.dumps({
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "ms": round((time.perf_counter() - started) * 1000),
        }))
        return response

    @app.exception_handler(RequestValidationError)
    async def explain_bad_input(_: Request, error: RequestValidationError):
        """Say which field is wrong without repeating the complaint."""
        problems = [
            {
                "field": name_field(item),
                "problem": item["msg"],
            }
            for item in error.errors()
        ]
        return JSONResponse({"detail": problems}, 422)

    @app.get("/health", responses={
        503: {"model": Health, "description": "Model or index not loaded"},
    })
    def health(
        response: Response, services: Services = Depends(get_services)
    ) -> Health:
        """Report what is loaded. 503 means scoring is not possible."""
        tools = services.tools
        status = "degraded" if services.problems else "ok"
        if tools is None:
            status = "unavailable"
            response.status_code = 503
        return Health(
            status=status,
            model=tools.model_name if tools else None,
            cases_indexed=len(tools.search.cases) if tools else 0,
            llm=services.llm.name,
            problems=services.problems,
        )

    @app.post("/predict", responses=ERRORS)
    def predict(
        complaint: Complaint, tools: Tools = Depends(get_tools)
    ) -> PredictReply:
        """Return the relief probability and the saved cutoff."""
        result = tools.predict(complaint)
        band = "High" if result.above_cutoff else "Normal"
        return PredictReply(**result.model_dump(), band=band)

    @app.post("/similar", responses=ERRORS)
    def similar(
        request: SimilarRequest, tools: Tools = Depends(get_tools)
    ) -> SimilarReply:
        """Return similar past cases with their outcomes."""
        return SimilarReply(cases=tools.find_similar(
            request, request.k, request.min_similarity
        ))

    @app.post("/triage", responses=ERRORS)
    def triage(
        complaint: Complaint,
        _: Tools = Depends(get_tools),
        services: Services = Depends(get_services),
    ) -> Brief:
        """Run the Triage Agent."""
        return services.triage.run(complaint)

    @app.post("/draft", responses=ERRORS)
    def draft(
        complaint: Complaint,
        _: Tools = Depends(get_tools),
        services: Services = Depends(get_services),
    ) -> DraftReply:
        """Run triage again, then the Draft Agent.

        The brief is rebuilt here so a caller cannot send in a false one.
        """
        brief = services.triage.run(complaint)
        return services.draft.run(complaint, brief)

    return app


app = create_app()
