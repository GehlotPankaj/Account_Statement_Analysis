"""
Training pipeline for the Anomaly Detection model.
"""

import os
import sys
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.ml.models.anomaly_model import AnomalyDetector
from app.utils.logger import ml_logger

logger = ml_logger


def generate_normal_transactions(n_samples: int = 2000) -> pd.DataFrame:
    """Generate synthetic normal transaction data for anomaly baseline."""
    records = []
    base_date = datetime(2024, 1, 1)

    for i in range(n_samples):
        txn_date = base_date + timedelta(days=random.randint(0, 365))
        amount = round(random.lognormvariate(3.5, 1.0), 2)  # Log-normal distribution
        amount = min(amount, 2000)  # Cap at reasonable amount

        records.append({
            "transaction_date": txn_date.date(),
            "description": f"NORMAL TXN {i}",
            "amount": amount,
            "transaction_type": random.choice(["debit", "credit"]),
        })

    return pd.DataFrame(records)


def train_anomaly_model():
    """Train the anomaly detection model."""
    logger.info("=" * 60)
    logger.info("TRAINING ANOMALY DETECTOR")
    logger.info("=" * 60)

    # Generate normal transaction data
    df = generate_normal_transactions(2000)
    logger.info(f"Generated {len(df)} normal transactions for baseline")

    # Train model
    detector = AnomalyDetector(contamination=0.05)
    detector.fit(df)

    # Save model
    model_dir = "app/static/models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "anomaly_detector.pkl")
    detector.save(model_path)

    # Test with some anomalous transactions
    test_anomalies = [
        {"amount": 50000, "transaction_date": datetime(2024, 6, 15).date(),
         "description": "SUSPICIOUS WIRE TRANSFER", "transaction_type": "debit"},
        {"amount": 5, "transaction_date": datetime(2024, 6, 15).date(),
         "description": "NORMAL COFFEE", "transaction_type": "debit"},
        {"amount": 9999, "transaction_date": datetime(2024, 6, 15).date(),
         "description": "LARGE PURCHASE", "transaction_type": "debit"},
    ]

    results = detector.detect_anomalies(test_anomalies)
    for r in results:
        status = "⚠️ ANOMALY" if r["is_anomaly"] else "✓ Normal"
        logger.info(
            f"  {status} | ${r['amount']:.2f} | {r['description']} | "
            f"Score: {r['anomaly_score']:.3f}"
        )

    logger.info("Anomaly detector training complete")
    return detector


if __name__ == "__main__":
    train_anomaly_model()
