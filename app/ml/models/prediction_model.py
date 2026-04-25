"""
Spending Prediction Model
Time-series forecasting for future spending using Gradient Boosting.
"""

import os
import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from app.utils.logger import ml_logger

logger = ml_logger


class SpendingPredictor:
    """
    Predicts future spending patterns using time-series features
    and gradient boosting regression.

    Provides:
    - Total spending forecast by period
    - Category-level predictions
    - Recurring payment detection
    - Budget recommendations
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
        )
        self.category_models: Dict[str, GradientBoostingRegressor] = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.historical_stats: Dict = {}

        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def train(self, transactions_df: pd.DataFrame):
        """
        Train the forecasting model on historical transaction data.

        Args:
            transactions_df: DataFrame with transaction_date, amount, category columns.
        """
        logger.info(f"Training spending predictor on {len(transactions_df)} transactions")

        df = transactions_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)

        # ── Aggregate daily spending ──────────────────────
        daily = df[df["transaction_type"] == "debit"].groupby(
            df["transaction_date"].dt.date
        )["amount"].sum().reset_index()
        daily.columns = ["date", "total_spent"]
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.sort_values("date")

        # ── Create time-series features ───────────────────
        X, y = self._create_time_features(daily)

        if len(X) < 10:
            logger.warning("Not enough data for training (need >= 10 days)")
            self._compute_historical_stats(df)
            return

        # Train overall model
        scaled_X = self.scaler.fit_transform(X)
        self.model.fit(scaled_X, y)

        # ── Train per-category models ─────────────────────
        categories = df["category"].dropna().unique()
        for cat in categories:
            cat_df = df[(df["category"] == cat) & (df["transaction_type"] == "debit")]
            cat_daily = cat_df.groupby(
                cat_df["transaction_date"].dt.date
            )["amount"].sum().reset_index()
            cat_daily.columns = ["date", "total_spent"]
            cat_daily["date"] = pd.to_datetime(cat_daily["date"])

            if len(cat_daily) >= 5:
                X_cat, y_cat = self._create_time_features(cat_daily)
                cat_model = GradientBoostingRegressor(
                    n_estimators=50, max_depth=3, random_state=42
                )
                cat_model.fit(X_cat, y_cat)
                self.category_models[cat] = cat_model

        self.is_trained = True
        self._compute_historical_stats(df)
        logger.info(f"Predictor trained with {len(self.category_models)} category models")

    def predict_next_month(self, reference_date: Optional[date] = None) -> dict:
        """
        Predict total spending for next 30 days.

        Returns:
            dict with predicted_total, confidence_lower, confidence_upper, by_category
        """
        if reference_date is None:
            reference_date = date.today()

        if not self.is_trained:
            return self._fallback_prediction()

        # Predict daily totals for next 30 days
        daily_predictions = []
        for i in range(1, 31):
            future_date = reference_date + timedelta(days=i)
            features = self._date_to_features(future_date)
            scaled = self.scaler.transform([features])
            pred = max(0, self.model.predict(scaled)[0])
            daily_predictions.append(pred)

        total = sum(daily_predictions)
        std = np.std(daily_predictions)

        # Category predictions
        by_category = {}
        for cat, cat_model in self.category_models.items():
            cat_total = 0
            for i in range(1, 31):
                future_date = reference_date + timedelta(days=i)
                features = self._date_to_features(future_date)
                pred = max(0, cat_model.predict([features])[0])
                cat_total += pred
            by_category[cat] = round(cat_total, 2)

        return {
            "period": f"{reference_date} to {reference_date + timedelta(days=30)}",
            "predicted_total": round(total, 2),
            "confidence_lower": round(max(0, total - 2 * std * np.sqrt(30)), 2),
            "confidence_upper": round(total + 2 * std * np.sqrt(30), 2),
            "daily_average": round(total / 30, 2),
            "by_category": by_category,
        }

    def predict_recurring_payments(self, transactions: List[dict]) -> List[dict]:
        """
        Identify recurring payments from transaction history.

        Uses description matching and regularity analysis.
        """
        df = pd.DataFrame(transactions)
        if df.empty:
            return []

        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

        recurring = []
        desc_groups = df.groupby("description")

        for desc, group in desc_groups:
            if len(group) < 2:
                continue

            group = group.sort_values("transaction_date")
            amounts = group["amount"].values
            dates = group["transaction_date"].values

            # Check amount consistency (within 10%)
            amount_std = np.std(amounts)
            amount_mean = np.mean(amounts)
            amount_consistent = (amount_std / amount_mean < 0.1) if amount_mean > 0 else False

            # Check date regularity
            if len(dates) >= 2:
                intervals = np.diff(dates).astype("timedelta64[D]").astype(int)
                interval_mean = np.mean(intervals)
                interval_std = np.std(intervals)
                date_regular = interval_std < 5 if len(intervals) > 0 else False

                if amount_consistent and date_regular:
                    frequency = "monthly" if 25 <= interval_mean <= 35 else \
                                "weekly" if 5 <= interval_mean <= 9 else \
                                "bi-weekly" if 12 <= interval_mean <= 16 else \
                                "quarterly" if 80 <= interval_mean <= 100 else "other"

                    next_date = pd.Timestamp(dates[-1]) + pd.Timedelta(days=int(interval_mean))

                    recurring.append({
                        "description": str(desc),
                        "amount": round(float(amount_mean), 2),
                        "frequency": frequency,
                        "confidence": round(1 - (interval_std / max(interval_mean, 1)), 2),
                        "next_expected_date": next_date.date().isoformat(),
                        "occurrence_count": len(group),
                    })

        return sorted(recurring, key=lambda x: x["amount"], reverse=True)

    def get_budget_recommendations(self, transactions: List[dict]) -> List[dict]:
        """
        Generate budget recommendations based on spending patterns.
        """
        df = pd.DataFrame(transactions)
        if df.empty:
            return []

        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])

        debits = df[df["transaction_type"] == "debit"]
        if debits.empty:
            return []

        # Monthly spending by category
        debits["month"] = debits["transaction_date"].dt.to_period("M")
        monthly_cat = debits.groupby(["month", "category"])["amount"].sum().reset_index()
        avg_by_cat = monthly_cat.groupby("category")["amount"].mean()

        total_avg = avg_by_cat.sum()
        recommendations = []

        # Budget allocation rules
        budget_rules = {
            "HOUSING": 0.30,
            "GROCERIES": 0.10,
            "TRANSPORTATION": 0.08,
            "UTILITIES": 0.05,
            "DINING": 0.05,
            "ENTERTAINMENT": 0.05,
            "SHOPPING": 0.08,
            "HEALTHCARE": 0.05,
            "SUBSCRIPTION": 0.03,
            "INSURANCE": 0.05,
            "EDUCATION": 0.05,
        }

        for cat, avg_spend in avg_by_cat.items():
            rule_pct = budget_rules.get(cat, 0.05)
            recommended = total_avg * rule_pct
            potential_savings = max(0, avg_spend - recommended)

            if avg_spend > recommended * 1.2:
                suggestion = f"Consider reducing {cat} spending by {potential_savings:.0f}/month"
            elif avg_spend < recommended * 0.8:
                suggestion = f"{cat} spending is within healthy range"
            else:
                suggestion = f"{cat} spending is on target"

            recommendations.append({
                "category": str(cat),
                "current_avg_spending": round(float(avg_spend), 2),
                "recommended_budget": round(float(recommended), 2),
                "potential_savings": round(float(potential_savings), 2),
                "suggestion": suggestion,
            })

        return sorted(recommendations, key=lambda x: x["potential_savings"], reverse=True)

    def _create_time_features(self, daily_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Create time-series features from daily spending data."""
        df = daily_df.copy()
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_month"] = df["date"].dt.day
        df["month"] = df["date"].dt.month
        df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

        # Lag features
        df["lag_1"] = df["total_spent"].shift(1).fillna(0)
        df["lag_7"] = df["total_spent"].shift(7).fillna(0)
        df["rolling_mean_7"] = df["total_spent"].rolling(7, min_periods=1).mean()
        df["rolling_mean_30"] = df["total_spent"].rolling(30, min_periods=1).mean()

        feature_cols = [
            "day_of_week", "day_of_month", "month", "is_weekend",
            "lag_1", "lag_7", "rolling_mean_7", "rolling_mean_30",
        ]

        X = df[feature_cols].values
        y = df["total_spent"].values
        return X, y

    def _date_to_features(self, d: date) -> list:
        """Convert a date to feature vector."""
        return [
            d.weekday(),         # day_of_week
            d.day,               # day_of_month
            d.month,             # month
            int(d.weekday() >= 5),  # is_weekend
            self.historical_stats.get("daily_avg", 0),  # lag_1 proxy
            self.historical_stats.get("daily_avg", 0),  # lag_7 proxy
            self.historical_stats.get("daily_avg", 0),  # rolling_mean_7
            self.historical_stats.get("daily_avg", 0),  # rolling_mean_30
        ]

    def _compute_historical_stats(self, df: pd.DataFrame):
        """Compute and store historical spending statistics."""
        debits = df[df["transaction_type"] == "debit"]["amount"].astype(float)
        dates = pd.to_datetime(df["transaction_date"])
        n_days = max(1, (dates.max() - dates.min()).days)

        self.historical_stats = {
            "total_spent": float(debits.sum()),
            "daily_avg": float(debits.sum() / n_days),
            "monthly_avg": float(debits.sum() / max(1, n_days / 30)),
            "max_single": float(debits.max()) if len(debits) > 0 else 0,
        }

    def _fallback_prediction(self) -> dict:
        """Use simple statistics when model isn't trained."""
        monthly = self.historical_stats.get("monthly_avg", 0)
        return {
            "period": "next 30 days",
            "predicted_total": round(monthly, 2),
            "confidence_lower": round(monthly * 0.7, 2),
            "confidence_upper": round(monthly * 1.3, 2),
            "daily_average": round(monthly / 30, 2),
            "by_category": {},
        }

    def save(self, path: str):
        """Save model to disk."""
        data = {
            "model": self.model,
            "category_models": self.category_models,
            "scaler": self.scaler,
            "historical_stats": self.historical_stats,
            "is_trained": self.is_trained,
        }
        joblib.dump(data, path)
        logger.info(f"Predictor saved to {path}")

    def load(self, path: str):
        """Load model from disk."""
        try:
            data = joblib.load(path)
            self.model = data["model"]
            self.category_models = data["category_models"]
            self.scaler = data["scaler"]
            self.historical_stats = data["historical_stats"]
            self.is_trained = data["is_trained"]
            logger.info(f"Predictor loaded from {path}")
        except Exception as e:
            logger.warning(f"Could not load predictor: {e}")
