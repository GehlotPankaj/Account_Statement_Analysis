"""
Anomaly Detection Service — wraps the ML anomaly model for the API layer.
"""

from typing import List
from app.ml.inference.model_server import model_server
from app.config import settings
from app.utils.logger import app_logger

logger = app_logger


class AnomalyDetectionService:
    """Service layer for anomaly detection."""

    def detect_anomalies(self, transactions: List[dict],
                         threshold: float = None) -> List[dict]:
        """
        Run anomaly detection on a list of transactions.
        Returns enriched transactions with anomaly scores.
        """
        if threshold is None:
            threshold = settings.ANOMALY_THRESHOLD

        detector = model_server.anomaly_detector
        results = detector.detect_anomalies(transactions, threshold=threshold)

        anomalies = [r for r in results if r["is_anomaly"]]
        logger.info(
            f"Anomaly detection: {len(anomalies)}/{len(results)} flagged "
            f"(threshold={threshold})"
        )
        return results

    def get_anomaly_summary(self, transactions: List[dict]) -> dict:
        """
        Generate a summary of anomalies in the transaction set.
        """
        results = self.detect_anomalies(transactions)
        anomalies = [r for r in results if r["is_anomaly"]]

        total_anomaly_amount = sum(float(a.get("amount", 0)) for a in anomalies)
        total_amount = sum(float(t.get("amount", 0)) for t in transactions)

        return {
            "total_transactions": len(transactions),
            "anomaly_count": len(anomalies),
            "anomaly_rate": round(len(anomalies) / max(len(transactions), 1) * 100, 2),
            "total_anomaly_amount": round(total_anomaly_amount, 2),
            "total_amount": round(total_amount, 2),
            "anomaly_percentage_of_total": round(
                total_anomaly_amount / max(total_amount, 1) * 100, 2
            ),
            "anomalies": anomalies,
        }

    def explain_anomaly(self, transaction: dict) -> str:
        """Get human-readable explanation for an anomalous transaction."""
        detector = model_server.anomaly_detector
        return detector.get_anomaly_explanation(transaction)
