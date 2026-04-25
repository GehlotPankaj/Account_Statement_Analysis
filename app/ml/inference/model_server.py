"""
Model Server — Singleton model loader for serving ML predictions in the API.
Lazy-loads models on first use and caches them in memory.
"""

import os
from typing import Optional

from app.ml.models.transaction_classifier import TransactionClassifier
from app.ml.models.anomaly_model import AnomalyDetector
from app.ml.models.prediction_model import SpendingPredictor
from app.ml.models.merchant_identifier import MerchantIdentifier
from app.config import settings
from app.utils.logger import ml_logger

logger = ml_logger


class ModelServer:
    """
    Singleton that manages ML model lifecycle.
    Loads models lazily on first request and keeps them in memory.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self._classifier: Optional[TransactionClassifier] = None
        self._anomaly_detector: Optional[AnomalyDetector] = None
        self._predictor: Optional[SpendingPredictor] = None
        self._merchant_identifier: Optional[MerchantIdentifier] = None

        self.model_dir = settings.MODEL_PATH
        logger.info("ModelServer initialized")

    @property
    def classifier(self) -> TransactionClassifier:
        """Get or load the transaction classifier."""
        if self._classifier is None:
            path = os.path.join(self.model_dir, "transaction_classifier.pkl")
            self._classifier = TransactionClassifier(model_path=path)
            if not self._classifier.is_trained:
                logger.warning("Classifier not trained — using keyword-based fallback")
        return self._classifier

    @property
    def anomaly_detector(self) -> AnomalyDetector:
        """Get or load the anomaly detector."""
        if self._anomaly_detector is None:
            path = os.path.join(self.model_dir, "anomaly_detector.pkl")
            self._anomaly_detector = AnomalyDetector(model_path=path)
        return self._anomaly_detector

    @property
    def predictor(self) -> SpendingPredictor:
        """Get or load the spending predictor."""
        if self._predictor is None:
            path = os.path.join(self.model_dir, "spending_predictor.pkl")
            self._predictor = SpendingPredictor(model_path=path)
        return self._predictor

    @property
    def merchant_identifier(self) -> MerchantIdentifier:
        """Get or load the merchant identifier."""
        if self._merchant_identifier is None:
            self._merchant_identifier = MerchantIdentifier()
        return self._merchant_identifier

    def reload_all(self):
        """Force reload all models from disk."""
        self._classifier = None
        self._anomaly_detector = None
        self._predictor = None
        self._merchant_identifier = None
        logger.info("All models will be reloaded on next access")

    def health_check(self) -> dict:
        """Check model availability status."""
        return {
            "classifier_trained": self.classifier.is_trained,
            "anomaly_fitted": self.anomaly_detector.is_fitted,
            "predictor_trained": self.predictor.is_trained,
            "merchant_db_size": len(self.merchant_identifier.merchant_db),
        }


# Global singleton instance
model_server = ModelServer()
