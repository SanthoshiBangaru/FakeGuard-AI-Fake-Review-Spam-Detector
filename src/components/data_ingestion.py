import sys
import os
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass

from src.logger import logger
from src.exception import CustomException


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("artifacts", "raw_reviews.csv")


DEMO_REVIEWS = {
    "🚫 Obvious Fake": {
        "text": "I received this product for FREE in exchange for my review!! ABSOLUTELY AMAZING!!! BEST PRODUCT EVER!!! Visit www.deals.com for exclusive discount code!!! 5 STARS!!! Perfect perfect perfect!!!",
        "rating": 5,
    },
    "⚠️ Subtle Fake": {
        "text": "This is incredible. It changed my life completely. Best thing I ever bought. Everything about it is perfect. Will buy again and again. Everyone needs this product.",
        "rating": 5,
    },
    "✅ Genuine (mixed)": {
        "text": "Bought this two months ago. Sound quality is good for the price, especially bass. The ear cushions started peeling after 6 weeks which is disappointing. Battery life is as advertised. Would consider buying again if they improve build quality.",
        "rating": 3,
    },
    "✅ Genuine (negative)": {
        "text": "Really disappointed with this purchase. The product stopped working after just 3 weeks. Customer service was slow to respond and didn't offer a full refund. Save your money and look elsewhere.",
        "rating": 1,
    },
    "🟡 Spam": {
        "text": "BUY NOW!! Click here for amazing deals!! https://cheapstuff.com DISCOUNT CODE: SAVE50!! Limited time offer!!!",
        "rating": 5,
    },
}

SAMPLE_HISTORY = [
    {"text": "Perfect product! Best ever!", "rating": 5, "date": datetime.now() - timedelta(days=1)},
    {"text": "Amazing! Incredible! Five stars!", "rating": 5, "date": datetime.now() - timedelta(days=1)},
    {"text": "Best purchase of my life!", "rating": 5, "date": datetime.now() - timedelta(days=2)},
    {"text": "Perfect perfect perfect! Love it!", "rating": 5, "date": datetime.now() - timedelta(days=2)},
    {"text": "Outstanding quality, highly recommend!", "rating": 5, "date": datetime.now() - timedelta(days=3)},
]


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def get_demo_reviews(self) -> dict:
        logger.info("Demo reviews loaded.")
        return DEMO_REVIEWS

    def get_sample_history(self) -> list:
        logger.info("Sample reviewer history loaded.")
        return SAMPLE_HISTORY

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Load and validate a CSV of reviews."""
        try:
            logger.info(f"Loading CSV from: {filepath}")
            df = pd.read_csv(filepath)
            if "text" not in df.columns or "rating" not in df.columns:
                raise ValueError("CSV must have 'text' and 'rating' columns.")
            df["rating"] = df["rating"].clip(1, 5).astype(int)
            df["text"] = df["text"].fillna("").astype(str)
            logger.info(f"CSV loaded successfully: {len(df)} rows.")
            return df
        except Exception as e:
            raise CustomException(e, sys)

    def save_raw(self, df: pd.DataFrame):
        """Persist raw data to artifacts/."""
        try:
            os.makedirs(os.path.dirname(self.config.raw_data_path), exist_ok=True)
            df.to_csv(self.config.raw_data_path, index=False)
            logger.info(f"Raw data saved to {self.config.raw_data_path}")
        except Exception as e:
            raise CustomException(e, sys)