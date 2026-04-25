"""
Training pipeline for the Spending Predictor.
"""

import os
import sys
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.ml.models.prediction_model import SpendingPredictor
from app.ml.models.transaction_classifier import CATEGORIES
from app.utils.logger import ml_logger

logger = ml_logger


def generate_historical_transactions(n_days: int = 365) -> pd.DataFrame:
    """Generate synthetic historical transactions for predictor training."""
    records = []
    base_date = datetime(2024, 1, 1)

    category_daily_avg = {
        "GROCERIES": 25, "DINING": 15, "TRANSPORTATION": 10,
        "UTILITIES": 5, "ENTERTAINMENT": 8, "SHOPPING": 20,
        "HEALTHCARE": 3, "HOUSING": 50, "SUBSCRIPTION": 2,
        "FEES": 1, "OTHER": 5,
    }

    for day_offset in range(n_days):
        txn_date = base_date + timedelta(days=day_offset)
        day_of_week = txn_date.weekday()

        for category, avg in category_daily_avg.items():
            # Probability of transaction occurring
            prob = 0.3 if category in ["HEALTHCARE", "HOUSING"] else 0.7
            if day_of_week >= 5:
                prob *= 1.3 if category in ["DINING", "ENTERTAINMENT", "SHOPPING"] else 0.5

            if random.random() < prob:
                # Amount with weekly seasonality
                seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * day_offset / 7)
                monthly_factor = 1 + 0.1 * np.sin(2 * np.pi * day_offset / 30)
                amount = round(avg * seasonal_factor * monthly_factor * random.uniform(0.5, 2.0), 2)

                records.append({
                    "transaction_date": txn_date.date(),
                    "description": f"{category} purchase",
                    "amount": amount,
                    "transaction_type": "debit",
                    "category": category,
                })

        # Add salary on 1st of each month
        if txn_date.day == 1:
            records.append({
                "transaction_date": txn_date.date(),
                "description": "MONTHLY SALARY CREDIT",
                "amount": round(random.uniform(5000, 8000), 2),
                "transaction_type": "credit",
                "category": "SALARY",
            })

    return pd.DataFrame(records)


def train_prediction_model():
    """Train the spending prediction model."""
    logger.info("=" * 60)
    logger.info("TRAINING SPENDING PREDICTOR")
    logger.info("=" * 60)

    # Generate historical data
    df = generate_historical_transactions(365)
    logger.info(f"Generated {len(df)} historical transactions over 365 days")

    # Train predictor
    predictor = SpendingPredictor()
    predictor.train(df)

    # Save model
    model_dir = "app/static/models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "spending_predictor.pkl")
    predictor.save(model_path)

    # Test prediction
    forecast = predictor.predict_next_month()
    logger.info(f"Next month forecast: ${forecast['predicted_total']:.2f}")
    logger.info(f"  Range: ${forecast['confidence_lower']:.2f} - ${forecast['confidence_upper']:.2f}")

    # Test recurring detection
    recurring = predictor.predict_recurring_payments(df.to_dict("records"))
    logger.info(f"Detected {len(recurring)} recurring payments")
    for r in recurring[:5]:
        logger.info(f"  {r['description']}: ${r['amount']:.2f} ({r['frequency']})")

    # Test budget recommendations
    recommendations = predictor.get_budget_recommendations(df.to_dict("records"))
    logger.info(f"Generated {len(recommendations)} budget recommendations")

    logger.info("Spending predictor training complete")
    return predictor


if __name__ == "__main__":
    train_prediction_model()
