"""
Anomaly Detection Model
Uses Isolation Forest and statistical methods to detect unusual transactions.
"""

import os
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple

import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.utils.logger import ml_logger

logger = ml_logger


class AnomalyDetector:
    """
    Multi-method anomaly detector for financial transactions.

    Methods:
    1. Isolation Forest (unsupervised ML)
    2. Statistical Z-score analysis
    3. Rule-based heuristics (time, amount, pattern)
    """

    def __init__(self, contamination: float = 0.05, model_path: Optional[str] = None):
        self.contamination = contamination
        self.isolation_forest = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.model_path = model_path

        # Statistical thresholds
        self._amount_stats = {"mean": 0, "std": 1, "q1": 0, "q3": 0}

        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def fit(self, transactions_df: pd.DataFrame):
        """
        Train the anomaly detector on historical (normal) transactions.

        Args:
            transactions_df: DataFrame with columns: amount, transaction_date,
                             description, transaction_type
        """
        logger.info(f"Fitting anomaly detector on {len(transactions_df)} transactions")

        features = self._extract_features(transactions_df)
        scaled = self.scaler.fit_transform(features)

        self.isolation_forest.fit(scaled)
        self.is_fitted = True

        # Store statistical baselines
        amounts = transactions_df["amount"].astype(float)
        self._amount_stats = {
            "mean": float(amounts.mean()),
            "std": float(amounts.std()) if amounts.std() > 0 else 1.0,
            "q1": float(amounts.quantile(0.25)),
            "q3": float(amounts.quantile(0.75)),
            "median": float(amounts.median()),
            "p99": float(amounts.quantile(0.99)),
        }

        logger.info("Anomaly detector fitted successfully")

    def detect_anomalies(self, transactions: List[dict],
                         threshold: float = 0.5) -> List[dict]:
        """
        Score transactions and flag anomalies.

        Returns:
            List of dicts with anomaly_score and is_anomaly added.
        """
        results = []
        for txn in transactions:
            score, reasons = self._score_transaction(txn)
            is_anomaly = score >= threshold

            results.append({
                **txn,
                "anomaly_score": round(score, 4),
                "is_anomaly": is_anomaly,
                "anomaly_reasons": reasons,
            })

        n_anomalies = sum(1 for r in results if r["is_anomaly"])
        logger.info(f"Detected {n_anomalies}/{len(results)} anomalies")
        return results

    def _score_transaction(self, txn: dict) -> Tuple[float, List[str]]:
        """
        Compute anomaly score (0 = normal, 1 = highly anomalous).
        Combines ML score with rule-based checks.
        """
        scores = []
        reasons = []

        amount = float(txn.get("amount", 0))

        # ── 1. Statistical Z-score ────────────────────────
        if self._amount_stats["std"] > 0:
            z = abs(amount - self._amount_stats["mean"]) / self._amount_stats["std"]
            if z > 3:
                scores.append(0.9)
                reasons.append(f"Amount ${amount:.2f} is {z:.1f} std deviations from mean")
            elif z > 2:
                scores.append(0.6)
                reasons.append(f"Amount ${amount:.2f} is unusually high (z={z:.1f})")
            else:
                scores.append(max(0, z / 5))

        # ── 2. Amount thresholds ──────────────────────────
        if amount > self._amount_stats.get("p99", float("inf")):
            scores.append(0.85)
            reasons.append(f"Amount exceeds 99th percentile (${self._amount_stats['p99']:.2f})")

        # ── 3. Round amount check ─────────────────────────
        if amount >= 1000 and amount % 100 == 0:
            scores.append(0.3)
            reasons.append("Large round amount — possible manual/suspicious transfer")

        # ── 4. Isolation Forest (if fitted) ───────────────
        if self.is_fitted:
            ml_score = self._ml_score(txn)
            scores.append(ml_score)
            if ml_score > 0.6:
                reasons.append("ML model flagged as unusual pattern")

        # ── 5. Weekend large transaction ──────────────────
        txn_date = txn.get("transaction_date")
        if txn_date and hasattr(txn_date, "weekday"):
            if txn_date.weekday() >= 5 and amount > self._amount_stats.get("q3", 0) * 2:
                scores.append(0.5)
                reasons.append("Large transaction on weekend")

        # Aggregate score
        final_score = max(scores) if scores else 0.0
        return final_score, reasons

    def _ml_score(self, txn: dict) -> float:
        """Get Isolation Forest anomaly score for a single transaction."""
        try:
            df = pd.DataFrame([txn])
            features = self._extract_features(df)
            scaled = self.scaler.transform(features)

            # decision_function: negative = anomaly, positive = normal
            raw_score = self.isolation_forest.decision_function(scaled)[0]

            # Normalize to 0-1 (lower raw_score = more anomalous)
            normalized = max(0, min(1, 0.5 - raw_score))
            return normalized
        except Exception as e:
            logger.debug(f"ML scoring failed: {e}")
            return 0.0

    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract numerical features for the ML model."""
        features = []

        # Amount features
        amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        features.append(amounts.values.reshape(-1, 1))
        features.append(np.log1p(amounts.abs().values).reshape(-1, 1))

        # Type encoding
        is_debit = (df.get("transaction_type", "debit") == "debit").astype(int)
        features.append(is_debit.values.reshape(-1, 1))

        # Date features (if available)
        if "transaction_date" in df.columns:
            dates = pd.to_datetime(df["transaction_date"], errors="coerce")
            features.append(dates.dt.dayofweek.fillna(0).values.reshape(-1, 1))
            features.append(dates.dt.day.fillna(15).values.reshape(-1, 1))
        else:
            features.append(np.zeros((len(df), 1)))
            features.append(np.full((len(df), 1), 15))

        return np.hstack(features)

    def get_anomaly_explanation(self, txn: dict) -> str:
        """Generate a human-readable explanation for an anomalous transaction."""
        _, reasons = self._score_transaction(txn)
        if not reasons:
            return "No anomalies detected."
        return "; ".join(reasons)

    def save(self, path: str):
        """Save fitted model to disk."""
        data = {
            "isolation_forest": self.isolation_forest,
            "scaler": self.scaler,
            "amount_stats": self._amount_stats,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(data, path)
        logger.info(f"Anomaly model saved to {path}")

    def load(self, path: str):
        """Load fitted model from disk."""
        try:
            data = joblib.load(path)
            self.isolation_forest = data["isolation_forest"]
            self.scaler = data["scaler"]
            self._amount_stats = data["amount_stats"]
            self.is_fitted = data["is_fitted"]
            logger.info(f"Anomaly model loaded from {path}")
        except Exception as e:
            logger.warning(f"Could not load anomaly model: {e}")
