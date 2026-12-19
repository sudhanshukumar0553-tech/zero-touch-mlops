"""Unit and latency integration tests for the Sentiment Analysis FastAPI service."""

import time
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from app.main import app


MAX_LATENCY_SECONDS = 2.0
MAX_LATENCY_MS = 2000.0


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Create a TestClient with FastAPI lifespan startup/shutdown hooks enabled."""
    with TestClient(app) as test_client:
        yield test_client


def test_root_serves_frontend_html(client: TestClient) -> None:
    """GET / should return 200 OK with HTML frontend content."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Zero-Touch MLOps" in response.text
    assert "/predict" in response.text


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
