"""3-step sequential Multi-Agent LLM pipeline powered by Google Gemini with smart fallback."""

from dataclasses import dataclass
import json
import os
import re
import socket
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import httpx
from pydantic import BaseModel, Field

from app.model import SentimentPrediction


GEMINI_MODEL_FALLBACKS: Tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
)
DEFAULT_GEMINI_MODEL = GEMINI_MODEL_FALLBACKS[0]
GEMINI_TIMEOUT_MS = 15000

HIGH_URGENCY_TERMS = {
    "crash", "crashed", "crashing", "down", "outage", "broken", "urgent",
    "asap", "immediately", "critical", "failed", "failure", "error", "oom",
    "500", "vulnerability", "cve", "breach", "blocked", "unusable",
}
MEDIUM_URGENCY_TERMS = {
    "slow", "latency", "delay", "delayed", "issue", "bug", "problem",
    "disappointed", "frustrated", "confused", "trouble", "stuck", "retry",
}
NEGATION_OR_SARCASM_PATTERNS = (
    r"\bnot\s+(?:bad|terrible|horrible|awful|good|great|working)\b",
    r"\byeah\s+right\b",
    r"\bsure\b.*\bwhatever\b",
    r"\bthanks\s+a\s+lot\b",
    r"\bbut\b",
    r"\bhowever\b",
    r"\balthough\b",
)


class ContextEmotionSchema(BaseModel):
    """Structured output for Agent 1 (Context & Emotion Agent)."""

    emotion: str = Field(..., description="Primary emotion detected in the user text.")
    sarcasm_or_negation: str = Field(
        ...,
        description="Assessment of sarcasm, irony, contrast, or negation in the text.",
    )
    intent: str = Field(..., description="Inferred user intent or goal.")
    urgency: Literal["Low", "Medium", "High"] = Field(
        ...,
        description="Action urgency level: Low, Medium, or High.",
    )
    summary: str = Field(
        ...,
        description="Concise 1-2 sentence synthesis of context, emotion, and urgency.",
    )


class ReplyDrafterSchema(BaseModel):
    """Structured output for Agent 2 (Reply Drafter Agent)."""

    tone: str = Field(..., description="Intended communication tone of the draft.")
    draft_reply: str = Field(
        ...,
        description="Helpful, empathetic reply tailored to the text and Agent 1 context.",
    )


class CriticSafetySchema(BaseModel):
    """Structured output for Agent 3 (Critic & Safety Agent)."""

    quality_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Quality score from 1 to 10 evaluating tone, clarity, and helpfulness.",
    )
    review_notes: str = Field(
        ...,
        description="Short audit note on tone, clarity, and safety.",
    )
    final_reply: str = Field(
        ...,
        description="Final polished, safe, customer-ready reply.",
    )


@dataclass(frozen=True)
class AgentStepResult:
    """Execution trace entry for a single agent step."""

    step: int
    name: str
    status: Literal["completed", "simulated"]
    output: str
    latency_ms: float


@dataclass(frozen=True)
class MultiAgentResult:
    """Aggregated outcome from the 3-agent sequential pipeline."""

    mode: Literal["live_llm", "demo_fallback"]
    llm_model: str
    fallback_reason: Optional[str]
    emotion: str
    sarcasm_or_negation: str
    intent: str
    urgency: Literal["Low", "Medium", "High"]
    quality_score: int
    final_reply: str
    agents: List[AgentStepResult]
    total_latency_ms: float


def get_configured_gemini_model() -> str:
    """Return the primary configured Gemini model name from GEMINI_MODEL env var."""
    configured = os.environ.get("GEMINI_MODEL", "").strip()
    return configured or DEFAULT_GEMINI_MODEL


def get_gemini_model_candidates() -> List[str]:
    """Return ordered deduplicated Gemini models to try for live inference."""
    configured = os.environ.get("GEMINI_MODEL", "").strip()
    candidates: List[str] = []
    if configured:
        candidates.append(configured)
    for model_name in GEMINI_MODEL_FALLBACKS:
        if model_name not in candidates:
            candidates.append(model_name)
    return candidates


def resolve_gemini_api_key(header_api_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from request header first, then GEMINI_API_KEY env var."""
    if header_api_key and header_api_key.strip():
        return header_api_key.strip()
    return os.environ.get("GEMINI_API_KEY", "").strip()


class MultiAgentPipeline:
    """Sequential 3-agent orchestration over Gemini with model fallback and rule fallback."""

    def analyze(
        self,
        text: str,
        baseline: SentimentPrediction,
        header_api_key: Optional[str] = None,
    ) -> MultiAgentResult:
        """Run VADER-grounded 3-agent pipeline using Gemini models or rule-based fallback."""
        candidates = get_gemini_model_candidates()
        primary_model = candidates[0]
        api_key = resolve_gemini_api_key(header_api_key)

        if not api_key:
            return self._run_demo_fallback(
                text=text,
                baseline=baseline,
                configured_model=primary_model,
                reason="No Gemini API key provided; running smart rule-based simulation.",
            )

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )

        last_exc: Optional[Exception] = None
        last_model: str = primary_model
        failed_attempts: List[str] = []

        for model_name in candidates:
            last_model = model_name
            try:
                return self._run_live_gemini_for_model(
                    client=client,
                    text=text,
                    baseline=baseline,
                    model_name=model_name,
                )
            except Exception as exc:  # noqa: BLE001 — try next fallback model or degrade cleanly
                last_exc = exc
                short_err = self._extract_short_error(exc, api_key)
                failed_attempts.append(f"{model_name}: {short_err}")
                if self._should_abort_model_retries(exc):
                    break

        reason = self._format_fallback_reason(
            last_exc=last_exc,
            last_model=last_model,
            failed_attempts=failed_attempts,
            api_key=api_key,
        )
        return self._run_demo_fallback(
            text=text,
            baseline=baseline,
            configured_model=primary_model,
            reason=reason,
        )

    @staticmethod
    def _redact_secret(message: str, api_key: str) -> str:
        """Remove any occurrence of API key or query key parameters from text."""
        sanitized = message
        if api_key:
            sanitized = sanitized.replace(api_key, "[REDACTED]")
        sanitized = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", sanitized)
        sanitized = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "[REDACTED]", sanitized)
        return sanitized

    @classmethod
    def _extract_short_error(cls, exc: Exception, api_key: str) -> str:
        """Extract a concise, secret-free summary of an SDK or transport exception."""
        if isinstance(exc, (httpx.ConnectError, socket.gaierror)):
            return "Network/DNS unreachable"
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            return "Request timed out"

        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None)
        raw_message = getattr(exc, "message", None) or str(exc)
        cleaned = cls._redact_secret(" ".join(str(raw_message).split()), api_key)

        if code or status:
            prefix = " ".join(str(part) for part in (code, status) if part)
            detail = cleaned[:90].rstrip()
            if detail and detail not in prefix:
                return f"{prefix} ({detail})"
            return prefix

        return (cleaned[:95] or exc.__class__.__name__).rstrip()

    @classmethod
    def _should_abort_model_retries(cls, exc: Exception) -> bool:
        """Return True when retrying other models cannot succeed (network/auth)."""
        network_or_timeout = (
            httpx.ConnectError,
            httpx.TimeoutException,
            socket.gaierror,
            TimeoutError,
        )
        if isinstance(exc, network_or_timeout):
            return True
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            msg = (getattr(exc, "message", None) or str(exc)).lower()
            if code == 401 or "api_key_invalid" in msg or "api key not valid" in msg:
                return True
        msg_lower = str(exc).lower()
        return any(
            marker in msg_lower
            for marker in ("api key not valid", "api_key_invalid", "nodename nor servname")
        )

    @classmethod
    def _format_fallback_reason(
        cls,
        last_exc: Optional[Exception],
        last_model: str,
        failed_attempts: List[str],
        api_key: str,
    ) -> str:
        """Build a short safe diagnostic banner reason for demo_fallback mode."""
        if last_exc is None:
            return "Live Gemini unavailable; switched to demo fallback."

        if isinstance(last_exc, (httpx.ConnectError, socket.gaierror)) or (
            "nodename nor servname" in str(last_exc).lower()
            or "operation not permitted" in str(last_exc).lower()
        ):
            return (
                "Network/DNS blocked reaching Gemini API (host/sandbox network restricted). "
                "Switched to demo fallback."
            )

        if isinstance(last_exc, (httpx.TimeoutException, TimeoutError)):
            return f"Gemini API timed out on {last_model}. Switched to demo fallback."

        summary = "; ".join(failed_attempts[-3:])
        summary = cls._redact_secret(summary, api_key)
        if len(summary) > 190:
            summary = summary[:187].rstrip() + "..."
        return f"Live Gemini failed ({summary}). Switched to demo fallback."

    @staticmethod
    def _strip_json_fences(raw_text: str) -> str:
        """Strip optional markdown code fences around JSON output."""
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return text

    @classmethod
    def _call_structured_gemini(
        cls,
        client: genai.Client,
        model_name: str,
        system_instruction: str,
        prompt: str,
        schema: Type[BaseModel],
    ) -> BaseModel:
        """Invoke Gemini and parse response strictly against the provided Pydantic schema."""
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed

        raw_text = getattr(response, "text", None) or ""
        cleaned_json = cls._strip_json_fences(raw_text)
        if not cleaned_json:
            raise ValueError("Empty structured response returned by Gemini.")
        return schema.model_validate_json(cleaned_json)

    def _run_live_gemini_for_model(
        self,
        client: genai.Client,
        text: str,
        baseline: SentimentPrediction,
        model_name: str,
    ) -> MultiAgentResult:
        """Execute all 3 agents sequentially against a specific Gemini model."""
        pipeline_start = time.perf_counter()

        # Agent 1: Context & Emotion Agent
        t1 = time.perf_counter()
        agent1_prompt = (
            f"User text: {json.dumps(text)}\n"
            f"Baseline VADER sentiment: {baseline.sentiment} "
            f"(confidence={baseline.confidence}, compound={baseline.compound_score}, "
            f"scores={baseline.scores}).\n"
            "Analyze the user's deeper emotion, detect any sarcasm/irony/negation, "
            "identify intent, and assign urgency (Low, Medium, or High)."
        )
        agent1_out: ContextEmotionSchema = self._call_structured_gemini(  # type: ignore[assignment]
            client=client,
            model_name=model_name,
            system_instruction=(
                "You are Agent 1 (Context & Emotion Agent) in an MLOps triage pipeline. "
                "Be concise, analytical, and accurate."
            ),
            prompt=agent1_prompt,
            schema=ContextEmotionSchema,
        )
        lat1 = round((time.perf_counter() - t1) * 1000.0, 2)

        # Agent 2: Reply Drafter Agent
        t2 = time.perf_counter()
        agent2_prompt = (
            f"User text: {json.dumps(text)}\n"
            f"Context & Emotion Analysis: emotion={agent1_out.emotion}, "
            f"sarcasm_or_negation={agent1_out.sarcasm_or_negation}, "
            f"intent={agent1_out.intent}, urgency={agent1_out.urgency}.\n"
            "Draft a helpful, empathetic, concise response tailored to this context."
        )
        agent2_out: ReplyDrafterSchema = self._call_structured_gemini(  # type: ignore[assignment]
            client=client,
            model_name=model_name,
            system_instruction=(
                "You are Agent 2 (Reply Drafter Agent). Write empathetic, practical, "
                "human-sounding responses without overpromising."
            ),
            prompt=agent2_prompt,
            schema=ReplyDrafterSchema,
        )
        lat2 = round((time.perf_counter() - t2) * 1000.0, 2)

        # Agent 3: Critic & Safety Agent
        t3 = time.perf_counter()
        agent3_prompt = (
            f"Original user text: {json.dumps(text)}\n"
            f"Urgency: {agent1_out.urgency} | Emotion: {agent1_out.emotion}\n"
            f"Draft reply from Agent 2: {json.dumps(agent2_out.draft_reply)}\n"
            "Audit the draft for tone, clarity, and safety. Assign a quality score (1-10) "
            "and produce the final polished reply."
        )
        agent3_out: CriticSafetySchema = self._call_structured_gemini(  # type: ignore[assignment]
            client=client,
            model_name=model_name,
            system_instruction=(
                "You are Agent 3 (Critic & Safety Agent). Ensure responses are polite, "
                "clear, safe, and directly address the user's needs."
            ),
            prompt=agent3_prompt,
            schema=CriticSafetySchema,
        )
        lat3 = round((time.perf_counter() - t3) * 1000.0, 2)
        total_latency_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)

        traces = [
            AgentStepResult(
                step=1,
                name="Context & Emotion Agent",
                status="completed",
                output=(
                    f"Emotion: {agent1_out.emotion} | Intent: {agent1_out.intent} | "
                    f"Urgency: {agent1_out.urgency} | "
                    f"Sarcasm/Negation: {agent1_out.sarcasm_or_negation}. {agent1_out.summary}"
                ),
                latency_ms=lat1,
            ),
            AgentStepResult(
                step=2,
                name="Reply Drafter Agent",
                status="completed",
                output=f"[Tone: {agent2_out.tone}] {agent2_out.draft_reply}",
                latency_ms=lat2,
            ),
            AgentStepResult(
                step=3,
                name="Critic & Safety Agent",
                status="completed",
                output=(
                    f"Quality Score: {agent3_out.quality_score}/10 — "
                    f"{agent3_out.review_notes}"
                ),
                latency_ms=lat3,
            ),
        ]

        return MultiAgentResult(
            mode="live_llm",
            llm_model=model_name,
            fallback_reason=None,
            emotion=agent1_out.emotion,
            sarcasm_or_negation=agent1_out.sarcasm_or_negation,
            intent=agent1_out.intent,
            urgency=agent1_out.urgency,
            quality_score=agent3_out.quality_score,
            final_reply=agent3_out.final_reply,
            agents=traces,
            total_latency_ms=total_latency_ms,
        )

    def _run_demo_fallback(
        self,
        text: str,
        baseline: SentimentPrediction,
        configured_model: str,
        reason: str,
    ) -> MultiAgentResult:
        """Deterministic rule-based 3-agent simulation for offline tests and keyless demos."""
        pipeline_start = time.perf_counter()

        # Agent 1: Context & Emotion Agent
        t1 = time.perf_counter()
        analysis = self._simulate_context_emotion(text, baseline)
        lat1 = round((time.perf_counter() - t1) * 1000.0, 3)

        # Agent 2: Reply Drafter Agent
        t2 = time.perf_counter()
        tone, draft_reply = self._simulate_reply_draft(text, baseline, analysis)
        lat2 = round((time.perf_counter() - t2) * 1000.0, 3)

        # Agent 3: Critic & Safety Agent
        t3 = time.perf_counter()
        quality_score, review_notes, final_reply = self._simulate_critic_safety(
            draft_reply=draft_reply,
            urgency=analysis["urgency"],
        )
        lat3 = round((time.perf_counter() - t3) * 1000.0, 3)
        total_latency_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 3)

        traces = [
            AgentStepResult(
                step=1,
                name="Context & Emotion Agent",
                status="simulated",
                output=(
                    f"Emotion: {analysis['emotion']} | Intent: {analysis['intent']} | "
                    f"Urgency: {analysis['urgency']} | "
                    f"Sarcasm/Negation: {analysis['sarcasm_or_negation']}."
                ),
                latency_ms=lat1,
            ),
            AgentStepResult(
                step=2,
                name="Reply Drafter Agent",
                status="simulated",
                output=f"[Tone: {tone}] {draft_reply}",
                latency_ms=lat2,
            ),
            AgentStepResult(
                step=3,
                name="Critic & Safety Agent",
                status="simulated",
                output=f"Quality Score: {quality_score}/10 — {review_notes}",
                latency_ms=lat3,
            ),
        ]

        return MultiAgentResult(
            mode="demo_fallback",
            llm_model=f"demo-simulator ({configured_model} fallback)",
            fallback_reason=reason,
            emotion=analysis["emotion"],
            sarcasm_or_negation=analysis["sarcasm_or_negation"],
            intent=analysis["intent"],
            urgency=analysis["urgency"],
            quality_score=quality_score,
            final_reply=final_reply,
            agents=traces,
            total_latency_ms=total_latency_ms,
        )

    @staticmethod
    def _simulate_context_emotion(
        text: str,
        baseline: SentimentPrediction,
    ) -> Dict[str, Any]:
        """Rule-based emotion, sarcasm/negation, intent, and urgency detector."""
        lowered = text.lower()
        tokens = set(re.findall(r"[a-z0-9]+", lowered))
        has_caps = any(word.isupper() and len(word) >= 3 for word in text.split())
        has_exclamation = "!" in text
        has_question = "?" in text

        negation_hits = [
            pattern for pattern in NEGATION_OR_SARCASM_PATTERNS if re.search(pattern, lowered)
        ]
        mixed_polarity = (
            baseline.scores["positive"] >= 0.15 and baseline.scores["negative"] >= 0.15
        )
        if mixed_polarity and negation_hits:
            sarcasm_or_negation = "Mixed polarity with contrastive/negation cues detected"
        elif negation_hits:
            sarcasm_or_negation = "Negation or contrastive phrasing shifts surface polarity"
        elif mixed_polarity:
            sarcasm_or_negation = "Mixed positive and negative signals present"
        else:
            sarcasm_or_negation = "None detected"

        if tokens & HIGH_URGENCY_TERMS or (baseline.sentiment == "negative" and has_caps):
            urgency: Literal["Low", "Medium", "High"] = "High"
        elif tokens & MEDIUM_URGENCY_TERMS or (
            baseline.sentiment == "negative" and has_exclamation
        ):
            urgency = "Medium"
        else:
            urgency = "Low"

        if tokens & {"crash", "crashed", "outage", "bug", "error", "broken", "oom", "500"}:
            intent = "Incident / Bug Report"
        elif has_question or tokens & {"how", "why", "help", "support", "can", "could"}:
            intent = "Support / Inquiry"
        elif baseline.sentiment == "positive":
            intent = "Positive Feedback / Endorsement"
        elif baseline.sentiment == "negative":
            intent = "Complaint / Experience Feedback"
        else:
            intent = "Informational Statement"

        if baseline.sentiment == "negative":
            emotion = "High Frustration / Concern" if urgency == "High" else "Disappointment"
        elif baseline.sentiment == "positive":
            if mixed_polarity or negation_hits:
                emotion = "Pleasant Surprise / Relief"
            elif has_exclamation or baseline.compound_score >= 0.6:
                emotion = "Enthusiasm / Delight"
            else:
                emotion = "Satisfaction / Approval"
        else:
            if has_question or mixed_polarity:
                emotion = "Curiosity / Mixed"
            else:
                emotion = "Calm / Objective"

        return {
            "emotion": emotion,
            "sarcasm_or_negation": sarcasm_or_negation,
            "intent": intent,
            "urgency": urgency,
        }

    @staticmethod
    def _simulate_reply_draft(
        text: str,
        baseline: SentimentPrediction,
        analysis: Dict[str, Any],
    ) -> Tuple[str, str]:
        """Generate a tailored empathetic draft reply from baseline and Agent 1 cues."""
        urgency = analysis["urgency"]
        intent = analysis["intent"]

        if baseline.sentiment == "negative" or urgency == "High":
            tone = "Empathetic & Action-Oriented"
            if urgency == "High":
                draft = (
                    "Thank you for flagging this right away—we understand how disruptive "
                    "this issue is. We are prioritizing investigation into what you reported "
                    "and will share root-cause diagnostics and a fix update as soon as possible."
                )
            else:
                draft = (
                    "Thank you for sharing this candid feedback. We recognize the friction you "
                    "experienced and would like to look into the details so we can improve your "
                    "experience promptly."
                )
        elif baseline.sentiment == "positive":
            tone = "Warm & Appreciative"
            if "Surprise" in analysis["emotion"]:
                draft = (
                    "We're really glad it exceeded expectations! Thank you for taking a moment "
                    "to share your experience—feel free to reach out anytime if you need anything."
                )
            else:
                draft = (
                    "Thank you so much for the positive feedback! We're thrilled the workflow "
                    "is delivering fast, reliable results for you."
                )
        elif "Inquiry" in intent:
            tone = "Clear & Supportive"
            draft = (
                "Thanks for reaching out with your question. Could you share any extra context "
                "around your setup or goal so we can provide the most accurate next steps?"
            )
        else:
            tone = "Concise & Professional"
            snippet = text[:70].rstrip() + ("..." if len(text) > 70 else "")
            draft = (
                f"Noted—thank you for the update regarding \"{snippet}\". "
                "Everything looks clear; let us know if you'd like deeper analysis or action items."
            )

        return tone, draft

    @staticmethod
    def _simulate_critic_safety(
        draft_reply: str,
        urgency: Literal["Low", "Medium", "High"],
    ) -> Tuple[int, str, str]:
        """Audit the draft reply for tone, clarity, and safety, then polish."""
        polished = " ".join(draft_reply.split())
        if not polished.endswith((".", "!", "?")):
            polished += "."

        score = 9 if urgency in {"High", "Low"} else 8
        notes = (
            "Tone is empathetic, non-defensive, and clear; "
            "no unsafe claims, blame-shifting, or unverified guarantees detected."
        )
        return score, notes, polished
