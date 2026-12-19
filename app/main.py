"""FastAPI application entrypoint for the Zero-Touch MLOps sentiment service."""

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import AsyncIterator, Literal

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from app.model import MODEL_VERSION, SentimentModel


STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


class HealthResponse(BaseModel):
    """Health-check payload reporting service readiness, model version, and uptime."""

    status: str = Field(..., description="Service operational status.")
    model_version: str = Field(..., description="Active sentiment model version.")
    uptime_seconds: float = Field(..., ge=0.0, description="Seconds since service startup.")


class PredictRequest(BaseModel):
    """Incoming payload for sentiment prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text content to analyze.",
        json_schema_extra={"example": "Zero-Touch MLOps makes deployments effortless!"},
    )

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        """Reject whitespace-only inputs after trimming."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Input text must not be blank or whitespace only.")
        return cleaned


class SentimentScores(BaseModel):
    """Normalized polarity proportions produced by VADER."""

    positive: float = Field(..., ge=0.0, le=1.0)
    neutral: float = Field(..., ge=0.0, le=1.0)
    negative: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    """Prediction response payload with confidence and latency metrics."""

    text: str
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    compound_score: float = Field(..., ge=-1.0, le=1.0)
    scores: SentimentScores
    model_version: str
    latency_ms: float = Field(..., ge=0.0)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the ML model once at startup and track process uptime."""
    application.state.start_time = time.monotonic()
    application.state.model = SentimentModel(version=MODEL_VERSION)
    yield


app = FastAPI(
    title="Zero-Touch MLOps Sentiment API",
    description=(
        "Lightweight, production-ready sentiment analysis API packaged with Docker, "
        "scanned by Trivy, and deployed automatically via GitHub Actions and Render."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_model(request: Request) -> SentimentModel:
    """Return initialized model from app state (lazy fallback if lifespan bypassed)."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        model = SentimentModel(version=MODEL_VERSION)
        request.app.state.model = model
    return model


def _get_uptime_seconds(request: Request) -> float:
    """Compute elapsed uptime in seconds since application startup."""
    start_time = getattr(request.app.state, "start_time", None)
    if start_time is None:
        start_time = time.monotonic()
        request.app.state.start_time = start_time
    return round(max(0.0, time.monotonic() - start_time), 2)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend() -> HTMLResponse:
    """Serve the interactive web frontend."""
    html_content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html_content)


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health_check(request: Request) -> HealthResponse:
    """Return service health, loaded model version, and uptime in seconds."""
    model = _get_model(request)
    return HealthResponse(
        status="healthy",
        model_version=model.version,
        uptime_seconds=_get_uptime_seconds(request),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_sentiment(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict sentiment polarity, confidence score, and inference latency."""
    model = _get_model(request)
    result = model.predict(payload.text)
    return PredictResponse(
        text=payload.text,
        sentiment=result.sentiment,
        confidence=result.confidence,
        compound_score=result.compound_score,
        scores=SentimentScores(**result.scores),
        model_version=result.model_version,
        latency_ms=result.latency_ms,
    )
