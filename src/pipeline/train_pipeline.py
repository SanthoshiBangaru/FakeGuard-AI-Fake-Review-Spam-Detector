import sys
import pandas as pd
from src.logger import logger
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    """
    Runs the full batch analysis pipeline:
    Ingest CSV → Transform each row → Predict → Save report
    """

    def __init__(self, fake_threshold: float = 0.55, spam_threshold: float = 0.60):
        self.ingestion = DataIngestion()
        self.transformation = DataTransformation(fake_threshold, spam_threshold)
        self.trainer = ModelTrainer(fake_threshold, spam_threshold)

    def run(self, filepath: str) -> tuple[pd.DataFrame, dict]:
        """Run full pipeline on a CSV file. Returns (results_df, summary)."""
        try:
            logger.info("=== Train Pipeline Started ===")

            # Step 1: Ingest
            df = self.ingestion.load_csv(filepath)
            self.ingestion.save_raw(df)

            # Step 2 & 3: Transform + Predict each row
            all_results = []
            for _, row in df.iterrows():
                features = self.transformation.transform(str(row["text"]), int(row["rating"]))
                result = self.trainer.predict(features)
                all_results.append({
                    "text":       str(row["text"])[:80] + "...",
                    "rating":     row["rating"],
                    "fake_prob":  round(result["fake_prob"], 3),
                    "spam_prob":  round(result["spam_prob"], 3),
                    "anomaly":    round(result["anomaly_score"], 3),
                    "sentiment":  result["sentiment_label"],
                    "verdict":    result["verdict"],
                    "flag_count": len(result["flags"]),
                })

            # Step 4: Save report
            summary = self.trainer.save_report(all_results)

            logger.info("=== Train Pipeline Completed ===")
            return pd.DataFrame(all_results), summary

        except Exception as e:
            raise CustomException(e, sys) 