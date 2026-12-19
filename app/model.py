"""Lightweight sentiment analysis model wrapper backed by VADER."""

from dataclasses import dataclass
import time
from typing import Dict

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


MODEL_VERSION = "vader-sentiment-3.3.2"
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


@dataclass(frozen=True)
class SentimentPrediction:
    """Structured result returned by the sentiment inference engine."""

    sentiment: str
    confidence: float
    compound_score: float
    scores: Dict[str, float]
    model_version: str
    latency_ms: float


class SentimentModel:
    """Fast, low-memory sentiment model designed for constrained containers."""

    def __init__(self, version: str = MODEL_VERSION) -> None:
        self.version = version
        self._analyzer = SentimentIntensityAnalyzer()
        # Warm up analyzer lexicon and scoring path on startup.
        self._analyzer.polarity_scores("warmup")

    def predict(self, text: str) -> SentimentPrediction:
        """Run sentiment inference on input text and measure latency in ms."""
        start_time = time.perf_counter()
        raw_scores = self._analyzer.polarity_scores(text)
        compound = float(raw_scores["compound"])

        if compound >= POSITIVE_THRESHOLD:
            sentiment = "positive"
            confidence = min(1.0, 0.5 + 0.5 * compound)
        elif compound <= NEGATIVE_THRESHOLD:
            sentiment = "negative"
            confidence = min(1.0, 0.5 + 0.5 * abs(compound))
        else:
            sentiment = "neutral"
            confidence = min(1.0, max(0.0, float(raw_scores["neu"]) * (1.0 - abs(compound))))

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return SentimentPrediction(
            sentiment=sentiment,
            confidence=round(confidence, 4),
            compound_score=round(compound, 4),
            scores={
                "positive": round(float(raw_scores["pos"]), 4),
                "neutral": round(float(raw_scores["neu"]), 4),
                "negative": round(float(raw_scores["neg"]), 4),
            },
            model_version=self.version,
            latency_ms=round(latency_ms, 3),
        )
