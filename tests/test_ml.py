"""
ML Model Tests — unit tests for feature engineering, classifier, anomaly, and predictor.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Feature Engineering
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestFeatureEngineering:
    """Test feature creation from transactions."""

    def test_basic_features(self):
        from app.ml.feature_engineering import FeatureEngineer

        fe = FeatureEngineer()
        transactions = [
            {"amount": 45.67, "description": "AMAZON PURCHASE",
             "transaction_date": "2024-01-15", "transaction_type": "debit"},
            {"amount": 5000.00, "description": "SALARY CREDIT",
             "transaction_date": "2024-01-17", "transaction_type": "credit"},
        ]
        features = fe.create_features(transactions)
        assert len(features) == 2
        assert "amount" in features[0]
        assert "description_length" in features[0]

    def test_temporal_features(self):
        from app.ml.feature_engineering import FeatureEngineer

        fe = FeatureEngineer()
        transactions = [
            {"amount": 100, "description": "TEST",
             "transaction_date": "2024-01-15", "transaction_type": "debit"},
        ]
        features = fe.create_features(transactions)
        assert "day_of_week" in features[0]
        assert "day_of_month" in features[0]
        assert "is_weekend" in features[0]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Transaction Classifier
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestTransactionClassifier:
    """Test the ML classifier."""

    def test_keyword_fallback(self):
        from app.ml.models.transaction_classifier import TransactionClassifier

        classifier = TransactionClassifier()
        predictions = classifier.predict(
            ["WALMART GROCERY STORE", "UBER TRIP DOWNTOWN", "NETFLIX MONTHLY"],
            [85.00, 12.50, 15.99],
        )
        assert len(predictions) == 3
        assert predictions[0] in ["GROCERIES", "SHOPPING"]
        assert predictions[1] == "TRANSPORTATION"
        assert predictions[2] in ["ENTERTAINMENT", "SUBSCRIPTION"]

    def test_predict_with_confidence(self):
        from app.ml.models.transaction_classifier import TransactionClassifier

        classifier = TransactionClassifier()
        results = classifier.predict_with_confidence(
            ["STARBUCKS COFFEE"], [5.50]
        )
        assert len(results) == 1
        category, confidence = results[0]
        assert category == "DINING"
        assert 0 <= confidence <= 1

    def test_train_and_predict(self):
        from app.ml.models.transaction_classifier import TransactionClassifier

        classifier = TransactionClassifier()

        # Small training set
        descriptions = [
            "WALMART GROCERY", "KROGER STORE", "SAFEWAY MARKET",
            "UBER TRIP", "LYFT RIDE", "TAXI FARE",
            "STARBUCKS", "MCDONALD'S", "PIZZA HUT",
        ] * 5  # Repeat for minimum viable training
        amounts = [80, 60, 45, 15, 12, 20, 5, 8, 12] * 5
        labels = [
            "GROCERIES", "GROCERIES", "GROCERIES",
            "TRANSPORTATION", "TRANSPORTATION", "TRANSPORTATION",
            "DINING", "DINING", "DINING",
        ] * 5

        metrics = classifier.train(descriptions, amounts, labels)
        assert "accuracy_mean" in metrics
        assert metrics["accuracy_mean"] > 0

        # Predict with trained model
        preds = classifier.predict(["WHOLE FOODS MARKET", "UBER EATS"], [120, 25])
        assert len(preds) == 2


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Anomaly Detector
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestAnomalyDetector:
    """Test anomaly detection model."""

    def test_detect_basic(self):
        from app.ml.models.anomaly_model import AnomalyDetector

        detector = AnomalyDetector()

        # Fit with normal transactions
        normal_df = pd.DataFrame({
            "amount": np.random.lognormal(3, 0.5, 200),
            "transaction_date": pd.date_range("2024-01-01", periods=200),
            "description": ["Normal txn"] * 200,
            "transaction_type": ["debit"] * 200,
        })
        detector.fit(normal_df)

        # Test with anomalous transaction
        results = detector.detect_anomalies([
            {"amount": 50000, "transaction_date": "2024-06-15",
             "description": "SUSPICIOUS", "transaction_type": "debit"},
            {"amount": 25, "transaction_date": "2024-06-15",
             "description": "NORMAL COFFEE", "transaction_type": "debit"},
        ])
        assert len(results) == 2
        # The $50k transaction should be flagged
        assert results[0]["anomaly_score"] > results[1]["anomaly_score"]

    def test_get_explanation(self):
        from app.ml.models.anomaly_model import AnomalyDetector

        detector = AnomalyDetector()
        explanation = detector.get_anomaly_explanation({
            "amount": 99999, "anomaly_score": 0.95,
        })
        assert explanation is not None
        assert len(explanation) > 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Merchant Identifier
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestMerchantIdentifier:
    """Test merchant identification and normalization."""

    def test_identify_known_merchants(self):
        from app.ml.models.merchant_identifier import MerchantIdentifier

        identifier = MerchantIdentifier()
        result = identifier.extract_merchant_info("STARBUCKS COFFEE #12345")
        assert result["name"] is not None
        assert "STARBUCKS" in result["name"].upper() or result["name"] != ""

    def test_identify_amazon(self):
        from app.ml.models.merchant_identifier import MerchantIdentifier

        identifier = MerchantIdentifier()
        result = identifier.extract_merchant_info("AMAZON.COM *AB1234")
        assert result["name"] is not None

    def test_clean_description(self):
        from app.ml.models.merchant_identifier import MerchantIdentifier

        identifier = MerchantIdentifier()
        cleaned = identifier.clean_description("AMAZON.COM *ORDER#123 TX")
        assert len(cleaned) > 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Spending Predictor
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestSpendingPredictor:
    """Test spending prediction model."""

    def test_predict_recurring(self):
        from app.ml.models.prediction_model import SpendingPredictor

        predictor = SpendingPredictor()
        transactions = []
        for i in range(6):
            transactions.append({
                "description": "NETFLIX MONTHLY",
                "amount": 15.99,
                "transaction_date": (datetime(2024, 1, 15) + timedelta(days=30 * i)).date(),
                "transaction_type": "debit",
            })

        recurring = predictor.predict_recurring_payments(transactions)
        # Should detect Netflix as recurring
        assert len(recurring) >= 1

    def test_budget_recommendations(self):
        from app.ml.models.prediction_model import SpendingPredictor

        predictor = SpendingPredictor()
        transactions = [
            {"description": "GROCERY", "amount": 200, "category": "GROCERIES",
             "transaction_date": "2024-01-15", "transaction_type": "debit"},
            {"description": "DINING", "amount": 150, "category": "DINING",
             "transaction_date": "2024-01-16", "transaction_type": "debit"},
            {"description": "SALARY", "amount": 5000, "category": "SALARY",
             "transaction_date": "2024-01-01", "transaction_type": "credit"},
        ]

        recommendations = predictor.get_budget_recommendations(transactions)
        assert isinstance(recommendations, list)
