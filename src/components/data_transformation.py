import sys
import re
from collections import Counter
from datetime import datetime
from dataclasses import dataclass

from src.logger import logger
from src.exception import CustomException
from src.utils import (
    SPAM_PATTERNS, FAKE_PATTERNS,
    get_sentiment, compute_text_stats, jaccard_similarity,
)


@dataclass
class DataTransformationConfig:
    fake_threshold: float = 0.55
    spam_threshold: float = 0.60


class DataTransformation:
    def __init__(self, fake_threshold: float = 0.55, spam_threshold: float = 0.60):
        self.config = DataTransformationConfig(
            fake_threshold=fake_threshold,
            spam_threshold=spam_threshold,
        )

    def extract_spam_score(self, text: str, stats: dict) -> tuple[float, list]:
        """Rule-based spam scoring. Returns (score, flags)."""
        try:
            flags = []
            score = 0.05

            for pattern, label in SPAM_PATTERNS:
                field = text if label == "Excessive caps" else text.lower()
                if re.search(pattern, field, re.IGNORECASE):
                    score += 0.22
                    flags.append(("spam", label))

            score += stats["excl_ratio"] * 1.8
            score += stats["caps_ratio"] * 1.2

            if stats["word_count"] < 8:
                score += 0.15

            return min(score, 0.99), flags
        except Exception as e:
            raise CustomException(e, sys)

    def extract_fake_score(self, text: str, stats: dict, rating: int, sent_score: float) -> tuple[float, list]:
        """Rule-based fake-review scoring. Returns (score, flags)."""
        try:
            flags = []
            score = 0.05

            for pattern, label in FAKE_PATTERNS:
                if re.search(pattern, text.lower()):
                    score += 0.22
                    flags.append(("fake", label))

            if stats["ttr"] < 0.45:
                score += 0.18
                flags.append(("fake", "Low vocabulary diversity"))

            if stats["word_count"] < 8:
                score += 0.10
                flags.append(("both", "Very short review"))

            # Sentiment-rating mismatch
            expected = {1: (-1, -0.1), 2: (-0.6, 0.1), 3: (-0.2, 0.4), 4: (0.1, 0.9), 5: (0.3, 1.0)}
            lo, hi = expected.get(rating, (-1, 1))
            if sent_score < lo:
                mismatch = min((lo - sent_score) * 1.5, 0.5)
                score += mismatch
                flags.append(("fake", f"Negative sentiment but {rating}★ rating"))
            elif sent_score > hi:
                mismatch = min((sent_score - hi) * 1.5, 0.5)
                score += mismatch
                flags.append(("fake", f"Positive sentiment but {rating}★ rating"))

            return min(score, 0.99), flags
        except Exception as e:
            raise CustomException(e, sys)

    def extract_anomaly_score(self, text: str, rating: int, history: list) -> tuple[float, list]:
        """Behavioral anomaly detection from reviewer history."""
        try:
            flags = []
            score = 0.0

            if not history:
                return score, flags

            # Rating bias
            ratings = [r["rating"] for r in history] + [rating]
            dominant = Counter(ratings).most_common(1)[0]
            if dominant[1] / len(ratings) > 0.85:
                score += 0.30
                flags.append(("anomaly", f"Rating bias: {dominant[1]/len(ratings):.0%} are {dominant[0]}★"))

            # Velocity
            dates = [r["date"] for r in history if r.get("date")]
            if len(dates) >= 2:
                span = max((max(dates) - min(dates)).days, 1)
                rpd = len(dates) / span
                if rpd > 15:
                    score += 0.40
                    flags.append(("anomaly", f"Extreme velocity: {rpd:.1f} reviews/day"))
                elif rpd > 6:
                    score += 0.20
                    flags.append(("anomaly", f"High velocity: {rpd:.1f} reviews/day"))

            # Text similarity
            max_sim = max(
                (jaccard_similarity(text, h.get("text", "")) for h in history[-10:]),
                default=0.0,
            )
            if max_sim > 0.60:
                score += 0.35
                flags.append(("anomaly", f"High text similarity to past review: {max_sim:.0%}"))

            return min(score, 0.99), flags
        except Exception as e:
            raise CustomException(e, sys)

    def transform(self, text: str, rating: int, history: list = None) -> dict:
        """Full feature extraction pipeline for a single review."""
        try:
            logger.info(f"Transforming review | rating={rating} | words={len(text.split())}")
            history = history or []

            stats = compute_text_stats(text)
            sent_score, sent_label = get_sentiment(text)
            spam_score, spam_flags = self.extract_spam_score(text, stats)
            fake_score, fake_flags = self.extract_fake_score(text, stats, rating, sent_score)
            anomaly_score, anomaly_flags = self.extract_anomaly_score(text, rating, history)

            all_flags = spam_flags + fake_flags + anomaly_flags

            return {
                "spam_prob":       spam_score,
                "fake_prob":       fake_score,
                "anomaly_score":   anomaly_score,
                "sentiment_score": sent_score,
                "sentiment_label": sent_label,
                "flags":           all_flags,
                "text_stats":      stats,
            }
        except Exception as e:
            raise CustomException(e, sys)