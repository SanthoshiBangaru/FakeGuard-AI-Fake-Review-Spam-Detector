import sys
import os
import json
from dataclasses import dataclass

from src.logger import logger
from src.exception import CustomException


@dataclass
class ModelTrainerConfig:
    model_report_path: str = os.path.join("artifacts", "model_report.json")


class ModelTrainer:
    """
    Determines the final verdict from detection scores.
    Also handles threshold config and persisting model reports.
    """

    def __init__(self, fake_threshold: float = 0.55, spam_threshold: float = 0.60):
        self.fake_threshold = fake_threshold
        self.spam_threshold = spam_threshold
        self.config = ModelTrainerConfig()

    def predict(self, features: dict) -> dict:
        """Apply thresholds and return verdict + enriched result dict."""
        try:
            fake_prob  = features["fake_prob"]
            spam_prob  = features["spam_prob"]

            is_fake = fake_prob >= self.fake_threshold
            is_spam = spam_prob >= self.spam_threshold

            if is_fake and is_spam:
                verdict, verdict_color = "FAKE & SPAM", "🔴"
            elif is_fake:
                verdict, verdict_color = "LIKELY FAKE", "🟠"
            elif is_spam:
                verdict, verdict_color = "SPAM", "🟡"
            else:
                verdict, verdict_color = "LOOKS GENUINE", "🟢"

            logger.info(
                f"Verdict: {verdict} | fake={fake_prob:.3f} spam={spam_prob:.3f} "
                f"anomaly={features['anomaly_score']:.3f}"
            )

            return {
                **features,
                "is_fake":      is_fake,
                "is_spam":      is_spam,
                "verdict":      verdict,
                "verdict_color": verdict_color,
            }
        except Exception as e:
            raise CustomException(e, sys)

    def save_report(self, results: list[dict]):
        """Persist batch prediction report to artifacts/."""
        try:
            os.makedirs(os.path.dirname(self.config.model_report_path), exist_ok=True)
            summary = {
                "total":      len(results),
                "fake_count": sum(1 for r in results if r.get("is_fake")),
                "spam_count": sum(1 for r in results if r.get("is_spam")),
                "avg_fake_prob": round(sum(r["fake_prob"] for r in results) / max(len(results), 1), 4),
                "avg_spam_prob": round(sum(r["spam_prob"] for r in results) / max(len(results), 1), 4),
            }
            with open(self.config.model_report_path, "w") as f:
                json.dump(summary, f, indent=2)
            logger.info(f"Model report saved: {self.config.model_report_path}")
            return summary
        except Exception as e:
            raise CustomException(e, sys)