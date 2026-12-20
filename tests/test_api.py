"""Unit and latency integration tests for the Sentiment & Multi-Agent FastAPI service."""

import json
import time
from types import SimpleNamespace
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from app import agents as agents_module
from app.agents import MultiAgentPipelineSchema
from app.main import app


MAX_LATENCY_SECONDS = 2.0
MAX_LATENCY_MS = 2000.0


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Create a TestClient with FastAPI lifespan startup/shutdown hooks enabled."""
    with TestClient(app) as test_client:
        yield test_client


def test_root_serves_frontend_html(client: TestClient) -> None:
    """GET / should return 200 OK with upgraded interactive HTML frontend."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Zero-Touch MLOps" in response.text
    assert "/predict" in response.text
    assert "/agent-analyze" in response.text


def test_health_endpoint_returns_healthy(client: TestClient) -> None:
    """GET /health should return 200 with healthy status, model version, and uptime."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert isinstance(data["model_version"], str)
    assert len(data["model_version"]) > 0
    assert isinstance(data["uptime_seconds"], (int, float))
    assert data["uptime_seconds"] >= 0.0
    assert data["gemini_model"]
    assert isinstance(data["gemini_configured"], bool)


@pytest.mark.parametrize(
    ("text", "expected_sentiment"),
    [
        ("I love this MLOps pipeline, it is super fast and reliable!", "positive"),
        ("Terrible outage! Everything crashed and the service is completely broken.", "negative"),
        ("The service listens on port 8000 and serves HTTP traffic.", "neutral"),
        ("The release was not bad at all, actually quite impressive!", "positive"),
    ],
)
def test_predict_returns_valid_sentiment(
    client: TestClient,
    text: str,
    expected_sentiment: str,
) -> None:
    """POST /predict should return expected sentiment, bounded confidence, and metadata."""
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200

    data = response.json()
    assert data["text"] == text
    assert data["sentiment"] == expected_sentiment
    assert 0.0 <= data["confidence"] <= 1.0
    assert -1.0 <= data["compound_score"] <= 1.0
    assert isinstance(data["model_version"], str) and data["model_version"]

    scores = data["scores"]
    assert set(scores.keys()) == {"positive", "neutral", "negative"}
    assert all(0.0 <= score <= 1.0 for score in scores.values())


def test_predict_latency_under_two_seconds(client: TestClient) -> None:
    """Inference latency (both server-measured and end-to-end) must stay under 2 seconds."""
    samples = [
        "FastAPI + VADER runs effortlessly inside 512MB RAM.",
        "The build failed because of a critical CVE vulnerability.",
        "Deploying a Docker container to Render using GitHub Actions.",
    ]

    for sample in samples:
        start = time.perf_counter()
        response = client.post("/predict", json={"text": sample})
        elapsed_seconds = time.perf_counter() - start

        assert response.status_code == 200
        data = response.json()
        assert data["latency_ms"] >= 0.0
        assert data["latency_ms"] < MAX_LATENCY_MS
        assert elapsed_seconds < MAX_LATENCY_SECONDS


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t  "])
def test_predict_rejects_empty_or_whitespace_text(client: TestClient, bad_text: str) -> None:
    """POST /predict should return 422 validation error for blank inputs."""
    response = client.post("/predict", json={"text": bad_text})
    assert response.status_code == 422


def test_agent_analyze_demo_fallback_mode(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /agent-analyze should return 200 in demo_fallback mode when no API key is set."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text = "Urgent! Production API crashed with an OOM error and customers are blocked."

    response = client.post("/agent-analyze", json={"text": text})
    assert response.status_code == 200

    data = response.json()
    assert data["text"] == text
    assert data["mode"] == "demo_fallback"
    assert data["baseline"]["sentiment"] == "negative"
    assert data["urgency"] == "High"
    assert 1 <= data["quality_score"] <= 10
    assert isinstance(data["final_reply"], str) and len(data["final_reply"]) > 0
    assert data["total_latency_ms"] >= 0.0

    agents = data["agents"]
    assert len(agents) == 3
    assert [agent["step"] for agent in agents] == [1, 2, 3]
    assert [agent["name"] for agent in agents] == [
        "Context & Emotion Agent",
        "Reply Drafter Agent",
        "Critic & Safety Agent",
    ]
    for agent in agents:
        assert agent["status"] == "simulated"
        assert isinstance(agent["output"], str) and len(agent["output"]) > 0
        assert agent["latency_ms"] >= 0.0


def test_agent_analyze_graceful_fallback_on_api_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid key or upstream Gemini errors must fall back cleanly with 200 and no secret leak."""
    secret_key = "fake-secret-key-xyz"

    class FailingModels:
        def generate_content(self, **kwargs: object) -> object:
            raise RuntimeError(f"401 API key invalid: {secret_key}")

    class FailingClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FailingModels()

    monkeypatch.setattr(agents_module.genai, "Client", FailingClient)

    response = client.post(
        "/agent-analyze",
        json={"text": "Deployment was not bad at all, actually smooth!"},
        headers={"X-Gemini-Api-Key": secret_key},
    )
    assert response.status_code == 200
    assert secret_key not in response.text

    data = response.json()
    assert data["mode"] == "demo_fallback"
    assert isinstance(data["fallback_reason"], str)
    assert "Live Gemini failed" in data["fallback_reason"]
    assert len(data["agents"]) == 3
    assert data["baseline"]["sentiment"] == "positive"


def test_agent_analyze_transient_503_504_retry_and_fallback_order(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Should retry once after 1s on 503/504, then fall back across the stable model order."""
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    sleep_calls = []
    attempted_models = []
    monkeypatch.setattr(agents_module.time, "sleep", lambda sec: sleep_calls.append(sec))

    valid_output = MultiAgentPipelineSchema(
        emotion="Satisfaction",
        sarcasm_or_negation="None detected",
        intent="Positive Feedback",
        urgency="Low",
        context_summary="User likes the MLOps workflow.",
        draft_tone="Warm",
        draft_reply="Glad the workflow is fast and reliable for you.",
        quality_score=9,
        review_notes="Clear and polite.",
        final_reply="Glad the workflow is fast and reliable for you!",
    )

    class FallbackModels:
        def generate_content(self, **kwargs: object) -> object:
            model = str(kwargs["model"])
            attempted_models.append(model)
            if model == "gemini-2.5-flash":
                raise RuntimeError("503 UNAVAILABLE")
            if model == "gemini-2.5-flash-lite":
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("404 NOT_FOUND")
            return SimpleNamespace(parsed=valid_output)

    class FallbackClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FallbackModels()

    monkeypatch.setattr(agents_module.genai, "Client", FallbackClient)

    response = client.post(
        "/agent-analyze",
        json={"text": "FastAPI deployment was effortless!"},
        headers={"X-Gemini-Api-Key": "valid-mock-key"},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["mode"] == "live_llm"
    assert data["llm_model"] == "gemini-3.8-flash"
    assert data["fallback_reason"] is None
    assert sleep_calls == [1.0, 1.0]
    assert attempted_models == [
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ]


def test_agent_analyze_parses_fenced_json_response(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured parser should accept markdown-fenced JSON when response.parsed is None."""
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    payload_json = json.dumps(
        {
            "emotion": "Joy",
            "sarcasm_or_negation": "None detected",
            "intent": "Praise",
            "urgency": "Low",
            "context_summary": "Happy user.",
            "draft_tone": "Warm",
            "draft_reply": "Thanks for the kind words!",
            "quality_score": 9,
            "review_notes": "Great tone.",
            "final_reply": "Thank you for the kind words!",
        }
    )

    class FencedModels:
        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(parsed=None, text=f"```json\n{payload_json}\n```")

    class FencedClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FencedModels()

    monkeypatch.setattr(agents_module.genai, "Client", FencedClient)

    response = client.post(
        "/agent-analyze",
        json={"text": "Awesome service!"},
        headers={"X-Gemini-Api-Key": "valid-mock-key"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "live_llm"
    assert data["llm_model"] == "gemini-2.5-flash"
    assert data["final_reply"] == "Thank you for the kind words!"


def test_agent_analyze_live_llm_uses_single_gemini_call(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /agent-analyze should return 3 trace steps from ONE structured Gemini API call."""
    call_count = 0
    single_output = MultiAgentPipelineSchema(
        emotion="Enthusiasm",
        sarcasm_or_negation="None detected",
        intent="Positive Feedback",
        urgency="Low",
        context_summary="User is pleased with deployment automation.",
        draft_tone="Warm & Appreciative",
        draft_reply="Thanks for sharing! Glad the pipeline worked smoothly.",
        quality_score=10,
        review_notes="Polite, concise, and clear.",
        final_reply="Thank you for sharing! We are glad the pipeline worked smoothly.",
    )

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            nonlocal call_count
            call_count += 1
            return SimpleNamespace(parsed=single_output)

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setattr(agents_module.genai, "Client", FakeClient)

    response = client.post(
        "/agent-analyze",
        json={"text": "Zero-Touch MLOps is awesome!"},
        headers={"X-Gemini-Api-Key": "valid-mock-key"},
    )
    assert response.status_code == 200
    assert call_count == 1

    data = response.json()
    assert data["mode"] == "live_llm"
    assert data["llm_model"] == "gemini-2.5-flash"
    assert data["quality_score"] == 10
    assert data["urgency"] == "Low"
    assert data["emotion"] == "Enthusiasm"
    assert data["final_reply"] == "Thank you for sharing! We are glad the pipeline worked smoothly."
    assert len(data["agents"]) == 3
    assert [agent["name"] for agent in data["agents"]] == [
        "Context & Emotion Agent",
        "Reply Drafter Agent",
        "Critic & Safety Agent",
    ]
    assert all(agent["status"] == "completed" for agent in data["agents"])


def test_agent_analyze_rejects_blank_text(client: TestClient) -> None:
    """POST /agent-analyze should reject blank inputs with HTTP 422."""
    response = client.post("/agent-analyze", json={"text": "   "})
    assert response.status_code == 422


def test_vercel_entrypoint_exposes_fastapi_app() -> None:
    """api/index.py should expose FastAPI app, preserve paths, and normalize /api/index."""
    from api.index import app as vercel_app

    assert vercel_app is app
    with TestClient(vercel_app) as vercel_client:
        root_resp = vercel_client.get("/")
        index_resp = vercel_client.get("/api/index")
        index_slash_resp = vercel_client.get("/api/index/")
        health_resp = vercel_client.get("/health")
        prefixed_health_resp = vercel_client.get("/api/index/health")

    assert root_resp.status_code == 200
    assert "Zero-Touch MLOps" in root_resp.text
    assert index_resp.status_code == 200
    assert "Zero-Touch MLOps" in index_resp.text
    assert index_slash_resp.status_code == 200
    assert "Zero-Touch MLOps" in index_slash_resp.text
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
    assert prefixed_health_resp.status_code == 200
    assert prefixed_health_resp.json()["status"] == "healthy"
