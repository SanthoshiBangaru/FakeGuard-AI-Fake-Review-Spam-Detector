import sys
from src.logger import logger
from src.exception import CustomException
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class PredictPipeline:
    """
    Single-review inference pipeline:
    Transform → Predict → Return result dict
    """

    def __init__(self, fake_threshold: float = 0.55, spam_threshold: float = 0.60):
        self.transformation = DataTransformation(fake_threshold, spam_threshold)
        self.trainer = ModelTrainer(fake_threshold, spam_threshold)

    def predict(self, text: str, rating: int, history: list = None) -> dict:
        """Run full detection pipeline on a single review."""
        try:
            logger.info("=== Predict Pipeline Started ===")
            features = self.transformation.transform(text, rating, history or [])
            result = self.trainer.predict(features)
            logger.info("=== Predict Pipeline Completed ===")
            return result
        except Exception as e:
            raise CustomException(e, sys)