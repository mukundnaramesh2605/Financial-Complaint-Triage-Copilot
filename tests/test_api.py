"""API checks with made-up services, plus the reviewer screen."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import Services, create_app
from src.config import PROJECT_ROOT
from src.llm import MockLLM, UnavailableLLM
from tests.test_tools import make_tools

GOOD = {
    "narrative": "They charged a late fee on my card and refused to help",
    "product": "Credit card", "issue": "Fees or interest",
}


@pytest.fixture(scope="module")
def tools():
    return make_tools()


@pytest.fixture
def client(tools):
    app = create_app(lambda: Services(tools, MockLLM(), []))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json()["status"] == "ok"
    assert reply.json()["cases_indexed"] == 3
    assert reply.headers["X-Request-ID"]


def test_all_endpoints(client):
    predicted = client.post("/predict", json=GOOD).json()
    assert predicted["band"] == "High"
    similar = client.post("/similar", json={**GOOD, "k": 1}).json()
    assert len(similar["cases"]) == 1
    brief = client.post("/triage", json=GOOD).json()
    assert brief["relief_probability"] == predicted["relief_probability"]
    drafted = client.post("/draft", json=GOOD).json()
    assert drafted["approved"] and drafted["brief"]["priority"] == "High"


@pytest.mark.parametrize("body", [
    {}, {"narrative": ""}, {"narrative": "too short"},
    {"narrative": "x" * 50_001}, {**GOOD, "relief_probability": 1},
    {**GOOD, "date_received": "yesterday"},
])
def test_bad_input_gets_a_clear_422(client, body):
    reply = client.post("/triage", json=body)
    assert reply.status_code == 422
    assert set(reply.json()["detail"][0]) == {"field", "problem"}


def test_broken_json_names_the_body(client):
    reply = client.post("/triage", content='{"narrative": "I was')
    assert reply.status_code == 422
    assert reply.json()["detail"][0]["field"] == "body"


def test_documentation_matches_the_real_answers(client):
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert set(schemas["FieldProblem"]["properties"]) == {"field", "problem"}
    for path in ("/predict", "/similar", "/triage", "/draft"):
        post = spec["paths"][path]["post"]
        assert set(post["responses"]) == {"200", "422", "503"}
        error = post["responses"]["422"]["content"]["application/json"]
        assert error["schema"]["$ref"].endswith("/BadInput")
        body = post["requestBody"]["content"]["application/json"]["schema"]
        example = schemas[body["$ref"].split("/")[-1]]["examples"][0]
        assert client.post(path, json=example).status_code == 200


def test_missing_model_gives_503():
    app = create_app(lambda: Services(None, MockLLM(), ["Not loaded"]))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        reply = client.post("/triage", json=GOOD)
        assert reply.status_code == 503
        assert reply.json()["detail"] == "Not loaded"


def test_missing_llm_key_still_works_with_fallbacks(tools):
    services = Services(tools, UnavailableLLM("no key"), ["LLM not set up"])
    with TestClient(create_app(lambda: services)) as client:
        assert client.get("/health").json()["status"] == "degraded"
        drafted = client.post("/draft", json=GOOD).json()
    assert drafted["brief"]["extraction_source"] == "fallback"
    assert drafted["used_template"] and not drafted["approved"]


def test_complaint_text_is_never_logged(client, caplog):
    caplog.set_level("INFO", logger="triage-api")
    client.post("/triage", json=GOOD)
    client.post("/triage", json={"narrative": "secret"})
    assert "late fee" not in caplog.text and "secret" not in caplog.text
    lines = [r.message for r in caplog.records if r.name == "triage-api"]
    assert json.loads(lines[0])["path"] == "/triage"


def run_screen(monkeypatch, client) -> AppTest:
    """Open the reviewer screen with its calls sent to the test API."""
    monkeypatch.setattr(
        httpx, "get", lambda url, **_: client.get("/health")
    )
    monkeypatch.setattr(
        httpx, "post", lambda url, json, **_: client.post("/draft", json=json)
    )
    script = PROJECT_ROOT / "ui" / "app.py"
    return AppTest.from_file(str(script), default_timeout=20).run()


def press(app: AppTest, label: str) -> None:
    """Click the button with this label."""
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def test_reviewer_screen(monkeypatch, client):
    app = run_screen(monkeypatch, client)
    assert not app.exception
    press(app, "Load example")
    press(app, "Review complaint")
    assert "priority" in app.error[0].value + "".join(
        box.value for box in app.info
    )
    reply = next(a for a in app.text_area if "customer" in a.label)
    assert "[C1]" not in reply.value and len(reply.value.split()) > 40
    assert any("reviewer only" in text.value for text in app.markdown)
    assert len(app.dataframe) == 1


def test_reviewer_screen_explains_short_text(monkeypatch, client):
    app = run_screen(monkeypatch, client)
    press(app, "Review complaint")
    assert "narrative" in app.error[0].value
