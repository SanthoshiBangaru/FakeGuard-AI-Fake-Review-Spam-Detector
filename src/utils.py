import re
import sys
from collections import Counter
from src.logger import logger
from src.exception import CustomException


SPAM_PATTERNS = [
    (r"(https?://|www\.)\S+",                                                      "Contains URL"),
    (r"\b(buy now|click here|visit our|limited offer|discount code)\b",            "Promotional language"),
    (r"[A-Z]{5,}",                                                                  "Excessive caps"),
    (r"!{3,}",                                                                      "Excessive exclamation marks"),
    (r"\b(received (this|product|item) for free|in exchange for (my |an )?(honest )?review)\b", "Disclosed freebie"),
    (r"\b(i (was|am) (paid|compensated|given|sponsored))\b",                       "Paid review disclosure"),
]

FAKE_PATTERNS = [
    (r"\b(best|perfect|amazing|incredible|excellent)\b.{0,20}\b(best|perfect|amazing|incredible|excellent)\b", "Superlative stacking"),
    (r"\b5 stars?\b.{0,30}\b(amazing|incredible|best|perfect)\b",                  "5-star + superlative"),
    (r"(changed my life|best (thing|product|purchase) (i|of my))",                 "Hyperbolic claim"),
    (r"(\bperfect\b){2,}|\b(love love|best best|great great)\b",                   "Repeated superlatives"),
]

SENTIMENT_POS = {"good","great","excellent","amazing","love","best","perfect","happy","awesome","fantastic"}
SENTIMENT_NEG = {"bad","terrible","worst","awful","horrible","poor","hate","useless","broken","disappointing"}


def get_sentiment(text: str):
    """VADER if available, else simple lexicon."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        score = analyzer.polarity_scores(text)["compound"]
    except ImportError:
        words = set(text.lower().split())
        p = len(words & SENTIMENT_POS)
        n = len(words & SENTIMENT_NEG)
        score = round((p - n) / max(p + n, 1), 3)

    label = "positive" if score >= 0.05 else "negative" if score <= -0.05 else "neutral"
    return round(score, 3), label


def compute_text_stats(text: str) -> dict:
    """Return basic text statistics used by the classifier."""
    try:
        words = text.split()
        ttr = len(set(w.lower() for w in words)) / max(len(words), 1)
        excl_ratio = text.count("!") / max(len(text), 1)
        caps_ratio = sum(c.isupper() for c in text) / max(len(text), 1)
        return {
            "word_count":   len(words),
            "char_count":   len(text),
            "sentence_count": len(re.split(r"[.!?]+", text)),
            "excl_marks":   text.count("!"),
            "excl_ratio":   round(excl_ratio, 4),
            "caps_ratio":   round(caps_ratio, 4),
            "ttr":          round(ttr, 4),
        }
    except Exception as e:
        raise CustomException(e, sys)


def jaccard_similarity(text1: str, text2: str) -> float:
    """Word-level Jaccard similarity between two texts."""
    s1, s2 = set(text1.lower().split()), set(text2.lower().split())
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


logger.info("Utils module loaded.")