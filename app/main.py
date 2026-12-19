"""FastAPI application entrypoint for the Zero-Touch MLOps sentiment & agent service."""

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import AsyncIterator, List, Literal, Optional

from fastapi import FastAPI, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from app.agents import (
    MultiAgentPipeline,
    get_configured_gemini_model,
    resolve_gemini_api_key,
)
from app.model import MODEL_VERSION, SentimentModel


STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


class HealthResponse(BaseModel):
    """Health-check payload reporting service readiness, model version, and uptime."""

    status: str = Field(..., description="Service operational status.")
    model_version: str = Field(..., description="Active baseline sentiment model version.")
    uptime_seconds: float = Field(..., ge=0.0, description="Seconds since service startup.")
    gemini_model: str = Field(..., description="Configured Gemini LLM model for agent mode.")
    gemini_configured: bool = Field(
        ...,
        description="Whether a server-side GEMINI_API_KEY environment variable is set.",
    )


class PredictRequest(BaseModel):
    """Incoming payload for sentiment prediction and multi-agent analysis."""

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


class AgentTraceItem(BaseModel):
    """Single step trace inside the 3-agent sequential execution pipeline."""

    step: int = Field(..., ge=1, le=3)
    name: str
    status: Literal["completed", "simulated"]
    output: str
    latency_ms: float = Field(..., ge=0.0)


class AgentAnalyzeResponse(BaseModel):
    """Combined baseline VADER + 3-agent LLM pipeline response."""

    text: str
    baseline: PredictResponse
    mode: Literal["live_llm", "demo_fallback"]
    llm_model: str
    fallback_reason: Optional[str] = None
    emotion: str
    sarcasm_or_negation: str
    intent: str
    urgency: Literal["Low", "Medium", "High"]
    quality_score: int = Field(..., ge=1, le=10)
    final_reply: str
    agents: List[AgentTraceItem]
    total_latency_ms: float = Field(..., ge=0.0)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the baseline ML model and multi-agent orchestrator once at startup."""
    application.state.start_time = time.monotonic()
    application.state.model = SentimentModel(version=MODEL_VERSION)
    application.state.agent_pipeline = MultiAgentPipeline()
    yield


app = FastAPI(
    title="Zero-Touch MLOps Sentiment & Multi-Agent API",
    description=(
        "Lightweight VADER sentiment analysis + 3-step sequential Gemini multi-agent "
        "orchestration packaged with Docker, scanned by Trivy, and deployed on Render."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


def _get_model(request: Request) -> SentimentModel:
    """Return initialized model from app state (lazy fallback if lifespan bypassed)."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        model = SentimentModel(version=MODEL_VERSION)
        request.app.state.model = model
    return model


def _get_agent_pipeline(request: Request) -> MultiAgentPipeline:
    """Return initialized multi-agent orchestrator from app state."""
    pipeline = getattr(request.app.state, "agent_pipeline", None)
    if pipeline is None:
        pipeline = MultiAgentPipeline()
        request.app.state.agent_pipeline = pipeline
    return pipeline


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
    """Return service health, loaded model version, uptime, and Gemini config status."""
    model = _get_model(request)
    return HealthResponse(
        status="healthy",
        model_version=model.version,
        uptime_seconds=_get_uptime_seconds(request),
        gemini_model=get_configured_gemini_model(),
        gemini_configured=bool(resolve_gemini_api_key()),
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


@app.post(
    "/agent-analyze",
    response_model=AgentAnalyzeResponse,
    tags=["Multi-Agent Inference"],
)
async def agent_analyze(
    payload: PredictRequest,
    request: Request,
    x_gemini_api_key: Optional[str] = Header(default=None, alias="X-Gemini-Api-Key"),
) -> AgentAnalyzeResponse:
    """Run baseline VADER inference followed by the 3-step sequential LLM pipeline."""
    model = _get_model(request)
    pipeline = _get_agent_pipeline(request)

    baseline_pred = model.predict(payload.text)
    baseline_response = PredictResponse(
        text=payload.text,
        sentiment=baseline_pred.sentiment,
        confidence=baseline_pred.confidence,
        compound_score=baseline_pred.compound_score,
        scores=SentimentScores(**baseline_pred.scores),
        model_version=baseline_pred.model_version,
        latency_ms=baseline_pred.latency_ms,
    )

    agent_result = await run_in_threadpool(
        pipeline.analyze,
        payload.text,
        baseline_pred,
        x_gemini_api_key,
    )

    total_latency_ms = round(baseline_pred.latency_ms + agent_result.total_latency_ms, 3)

    return AgentAnalyzeResponse(
        text=payload.text,
        baseline=baseline_response,
        mode=agent_result.mode,
        llm_model=agent_result.llm_model,
        fallback_reason=agent_result.fallback_reason,
        emotion=agent_result.emotion,
        sarcasm_or_negation=agent_result.sarcasm_or_negation,
        intent=agent_result.intent,
        urgency=agent_result.urgency,
        quality_score=agent_result.quality_score,
        final_reply=agent_result.final_reply,
        agents=[
            AgentTraceItem(
                step=item.step,
                name=item.name,
                status=item.status,
                output=item.output,
                latency_ms=item.latency_ms,
            )
            for item in agent_result.agents
        ],
        total_latency_ms=total_latency_ms,
    )
