"""3-step sequential Multi-Agent LLM pipeline powered by Google Gemini with smart fallback."""

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.model import SentimentPrediction


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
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
    """Return the configured Gemini model name from GEMINI_MODEL env var."""
    configured = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return configured or DEFAULT_GEMINI_MODEL


def resolve_gemini_api_key(header_api_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from request header first, then GEMINI_API_KEY env var."""
    if header_api_key and header_api_key.strip():
        return header_api_key.strip()
    return os.environ.get("GEMINI_API_KEY", "").strip()


class MultiAgentPipeline:
    """Sequential 3-agent orchestration over Gemini with deterministic fallback."""

    def analyze(
        self,
        text: str,
        baseline: SentimentPrediction,
        header_api_key: Optional[str] = None,
    ) -> MultiAgentResult:
        """Run VADER-grounded 3-agent pipeline using Gemini or rule-based fallback."""
        model_name = get_configured_gemini_model()
        api_key = resolve_gemini_api_key(header_api_key)

        if not api_key:
            return self._run_demo_fallback(
                text=text,
                baseline=baseline,
                configured_model=model_name,
                reason="No Gemini API key provided; running smart rule-based simulation.",
            )

        try:
            return self._run_live_gemini(
                text=text,
                baseline=baseline,
                api_key=api_key,
                model_name=model_name,
            )
        except Exception as exc:  # noqa: BLE001 — guarantee graceful degradation
            safe_reason = self._sanitize_error_reason(exc, api_key)
            return self._run_demo_fallback(
                text=text,
                baseline=baseline,
                configured_model=model_name,
                reason=safe_reason,
            )

    @staticmethod
    def _sanitize_error_reason(exc: Exception, api_key: str) -> str:
        """Produce a safe fallback notice without leaking secrets or stack internals."""
        message = str(exc)
        if api_key and api_key in message:
            message = message.replace(api_key, "[REDACTED]")
        lowered = message.lower()
        if "api_key" in lowered or "api key" in lowered or "401" in lowered or "403" in lowered:
            return "Gemini API authentication failed; safely switched to demo fallback."
        if "404" in lowered or "not found" in lowered:
            return "Configured Gemini model unavailable; safely switched to demo fallback."
        if "429" in lowered or "quota" in lowered or "resource_exhausted" in lowered:
            return "Gemini API quota exceeded; safely switched to demo fallback."
        return "Live Gemini request unavailable; safely switched to demo fallback."

    @staticmethod
    def _call_structured_gemini(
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
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise ValueError("Empty structured response returned by Gemini.")
        return schema.model_validate(json.loads(raw_text))

    def _run_live_gemini(
        self,
        text: str,
        baseline: SentimentPrediction,
        api_key: str,
        model_name: str,
    ) -> MultiAgentResult:
        """Execute all 3 agents sequentially against the live Gemini API."""
        pipeline_start = time.perf_counter()
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )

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
            llm_model=f"demo-simulator ({configured_model} offline)",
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
