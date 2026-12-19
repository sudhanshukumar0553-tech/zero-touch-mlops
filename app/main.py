"""FastAPI application entrypoint for the Zero-Touch MLOps sentiment & agent service."""

from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time
from typing import AsyncIterator, Awaitable, Callable, Deque, Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, Header, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.agents import (
    MultiAgentPipeline,
    get_configured_gemini_model,
    resolve_gemini_api_key,
)
from app.model import MODEL_VERSION, SentimentModel


STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

MAX_TEXT_LENGTH = 5000
MAX_REQUEST_BODY_BYTES = 32768
RATE_LIMIT_MAX_REQUESTS = 60
RATE_LIMIT_WINDOW_SECONDS = 60.0
RATE_LIMIT_MAX_BUCKETS = 2048

DEFAULT_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)
DOCS_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)
DOCS_PATHS = {"/docs", "/docs/oauth2-redirect", "/redoc"}
RATE_LIMITED_PATHS = {"/predict", "/agent-analyze"}


class InMemoryRateLimiter:
    """Lightweight bounded sliding-window rate limiter per client IP."""

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_MAX_REQUESTS,
        window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
        max_buckets: int = RATE_LIMIT_MAX_BUCKETS,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_buckets = max_buckets
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, client_ip: str) -> Tuple[bool, int, int]:
        """Record a request if within limit. Returns (allowed, remaining, retry_after)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            if client_ip not in self._buckets and len(self._buckets) >= self.max_buckets:
                self._evict_stale_buckets(cutoff)

            bucket = self._buckets[client_ip]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            return True, remaining, 0

    def _evict_stale_buckets(self, cutoff: float) -> None:
        """Keep memory bounded under high IP churn."""
        stale_keys = [
            key for key, timestamps in self._buckets.items()
            if not timestamps or timestamps[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._buckets[key]
        if len(self._buckets) >= self.max_buckets:
            oldest_key = next(iter(self._buckets))
            del self._buckets[oldest_key]

    def reset(self) -> None:
        """Clear all rate-limit buckets."""
        with self._lock:
            self._buckets.clear()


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
        max_length=MAX_TEXT_LENGTH,
        description="Text content to analyze.",
        json_schema_extra={"example": "Zero-Touch MLOps makes deployments effortless!"},
    )

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        """Reject whitespace-only inputs and null bytes after trimming."""
        cleaned = value.replace("\x00", "").strip()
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
    """Load the baseline ML model, orchestrator, and rate limiter once at startup."""
    application.state.start_time = time.monotonic()
    application.state.model = SentimentModel(version=MODEL_VERSION)
    application.state.agent_pipeline = MultiAgentPipeline()
    application.state.rate_limiter = InMemoryRateLimiter()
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


def _get_rate_limiter(request: Request) -> InMemoryRateLimiter:
    """Return initialized in-memory rate limiter from app state."""
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = InMemoryRateLimiter()
        request.app.state.rate_limiter = limiter
    return limiter


def _get_uptime_seconds(request: Request) -> float:
    """Compute elapsed uptime in seconds since application startup."""
    start_time = getattr(request.app.state, "start_time", None)
    if start_time is None:
        start_time = time.monotonic()
        request.app.state.start_time = start_time
    return round(max(0.0, time.monotonic() - start_time), 2)


def _extract_client_ip(request: Request) -> str:
    """Extract client IP safely from proxy header or socket peer."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        candidate = forwarded.split(",")[0].strip()[:64]
        if candidate:
            return candidate
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


def _apply_security_headers(request: Request, response: Response) -> Response:
    """Attach standard HTTP security headers to every response."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        DOCS_CSP if request.url.path in DOCS_PATHS else DEFAULT_CSP
    )
    if request.url.path in RATE_LIMITED_PATHS:
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.middleware("http")
async def security_hardening_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Enforce payload size limits, per-IP rate limiting, safe errors, and headers."""
    if request.method in {"POST", "PUT", "PATCH"}:
        content_length_raw = request.headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                return _apply_security_headers(
                    request,
                    JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."}),
                )
            if content_length > MAX_REQUEST_BODY_BYTES:
                return _apply_security_headers(
                    request,
                    JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload too large."},
                    ),
                )

        body = await request.body()
        if len(body) > MAX_REQUEST_BODY_BYTES:
            return _apply_security_headers(
                request,
                JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload too large."},
                ),
            )

    rate_headers: Dict[str, str] = {}
    if request.method == "POST" and request.url.path in RATE_LIMITED_PATHS:
        limiter = _get_rate_limiter(request)
        client_ip = _extract_client_ip(request)
        allowed, remaining, retry_after = limiter.check(client_ip)
        rate_headers = {
            "X-RateLimit-Limit": str(limiter.max_requests),
            "X-RateLimit-Remaining": str(remaining),
        }
        if not allowed:
            rate_headers["Retry-After"] = str(retry_after)
            return _apply_security_headers(
                request,
                JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please try again shortly."},
                    headers=rate_headers,
                ),
            )

    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 — never expose tracebacks or secrets
        response = JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    for header_name, header_val in rate_headers.items():
        response.headers[header_name] = header_val

    return _apply_security_headers(request, response)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return structured 422 errors without reflecting raw oversized or sensitive inputs."""
    safe_errors = [
        {
            "loc": err.get("loc", ()),
            "msg": str(err.get("msg", "Invalid input")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return _apply_security_headers(  # type: ignore[return-value]
        request,
        JSONResponse(status_code=422, content={"detail": safe_errors}),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Ensure unhandled exceptions never leak stack traces or environment secrets."""
    return _apply_security_headers(  # type: ignore[return-value]
        request,
        JSONResponse(status_code=500, content={"detail": "Internal server error."}),
    )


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
