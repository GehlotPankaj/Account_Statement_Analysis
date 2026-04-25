"""
Predictor Service — wraps ML spending predictor for the API layer.
"""

from typing import List, Optional
from datetime import date

from app.ml.inference.model_server import model_server
from app.utils.logger import app_logger

logger = app_logger


class PredictorService:
    """Service layer for spending prediction and budget recommendations."""

    def forecast_spending(self, transactions: List[dict],
                          months: int = 1) -> dict:
        """
        Generate spending forecast for the next N months.
        """
        predictor = model_server.predictor

        # If predictor isn't trained, train it on provided data
        if not predictor.is_trained and transactions:
            import pandas as pd
            df = pd.DataFrame(transactions)
            predictor.train(df)

        forecast = predictor.predict_next_month()
        forecast["months"] = months

        if months > 1:
            forecast["predicted_total"] = round(forecast["predicted_total"] * months, 2)
            forecast["confidence_lower"] = round(forecast["confidence_lower"] * months, 2)
            forecast["confidence_upper"] = round(forecast["confidence_upper"] * months, 2)

        return forecast

    def get_recurring_payments(self, transactions: List[dict]) -> List[dict]:
        """Identify recurring payments."""
        predictor = model_server.predictor
        return predictor.predict_recurring_payments(transactions)

    def get_budget_recommendations(self, transactions: List[dict]) -> List[dict]:
        """Generate personalized budget recommendations."""
        predictor = model_server.predictor
        return predictor.get_budget_recommendations(transactions)
