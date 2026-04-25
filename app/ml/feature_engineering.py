"""
Feature Engineering Pipeline
Creates numerical, textual, temporal, and behavioral features from transactions.
"""

import numpy as np
import pandas as pd
from typing import Optional
from datetime import datetime


class FeatureEngineer:
    """
    Transforms raw transaction data into ML-ready features.
    Produces text, numerical, temporal, and behavioral feature columns.
    """

    CATEGORIES = [
        "GROCERIES", "DINING", "TRANSPORTATION", "UTILITIES",
        "ENTERTAINMENT", "SHOPPING", "HEALTHCARE", "HOUSING",
        "TRANSFER", "SALARY", "INVESTMENT", "SUBSCRIPTION",
        "INSURANCE", "EDUCATION", "TRAVEL", "ATM_WITHDRAWAL",
        "FEES", "OTHER",
    ]

    def __init__(self):
        self.fitted = False
        self._amount_mean = 0.0
        self._amount_std = 1.0

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create a comprehensive feature matrix from a transactions DataFrame.

        Expected columns: transaction_date, description, amount, transaction_type
        """
        result = df.copy()

        # ── Numerical Features ───────────────────────────
        result = self._add_numerical_features(result)

        # ── Temporal Features ────────────────────────────
        result = self._add_temporal_features(result)

        # ── Text Features ────────────────────────────────
        result = self._add_text_features(result)

        # ── Behavioral Features ──────────────────────────
        result = self._add_behavioral_features(result)

        return result

    def _add_numerical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Amount-based numerical features."""
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        df["log_amount"] = np.log1p(df["amount"].abs())
        df["amount_zscore"] = (
            (df["amount"] - df["amount"].mean()) / df["amount"].std()
            if df["amount"].std() > 0
            else 0
        )

        # Rolling statistics
        df = df.sort_values("transaction_date")
        df["rolling_mean_7"] = df["amount"].rolling(window=7, min_periods=1).mean()
        df["rolling_std_7"] = df["amount"].rolling(window=7, min_periods=1).std().fillna(0)
        df["rolling_mean_30"] = df["amount"].rolling(window=30, min_periods=1).mean()

        # Percentile rank
        df["amount_percentile"] = df["amount"].rank(pct=True)

        # Is round amount
        df["is_round_amount"] = (df["amount"] % 10 == 0).astype(int)

        return df

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Time-based features."""
        dates = pd.to_datetime(df["transaction_date"], errors="coerce")

        df["day_of_week"] = dates.dt.dayofweek       # 0=Mon, 6=Sun
        df["day_of_month"] = dates.dt.day
        df["month"] = dates.dt.month
        df["quarter"] = dates.dt.quarter
        df["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
        df["is_month_start"] = (dates.dt.day <= 5).astype(int)
        df["is_month_end"] = (dates.dt.day >= 25).astype(int)
        df["week_of_year"] = dates.dt.isocalendar().week.astype(int)

        # Cyclical encoding for day of week
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Cyclical encoding for month
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        return df

    def _add_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Description text features."""
        desc = df["description"].fillna("").astype(str)

        df["desc_length"] = desc.str.len()
        df["desc_word_count"] = desc.str.split().str.len()
        df["desc_has_number"] = desc.str.contains(r"\d", regex=True).astype(int)
        df["desc_is_upper"] = desc.str.isupper().astype(int)

        # Common keywords
        keywords = {
            "atm": "ATM_WITHDRAWAL",
            "transfer": "TRANSFER",
            "upi": "TRANSFER",
            "neft": "TRANSFER",
            "salary": "SALARY",
            "grocery": "GROCERIES",
            "food": "DINING",
            "restaurant": "DINING",
            "uber": "TRANSPORTATION",
            "amazon": "SHOPPING",
            "netflix": "SUBSCRIPTION",
            "insurance": "INSURANCE",
            "hospital": "HEALTHCARE",
            "pharmacy": "HEALTHCARE",
            "rent": "HOUSING",
            "electric": "UTILITIES",
            "gas": "UTILITIES",
            "water": "UTILITIES",
        }
        desc_lower = desc.str.lower()
        for kw, _ in keywords.items():
            df[f"kw_{kw}"] = desc_lower.str.contains(kw, na=False).astype(int)

        return df

    def _add_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Behavioral / pattern features."""
        # Transaction type encoding
        df["is_debit"] = (df["transaction_type"] == "debit").astype(int)

        # Merchant frequency (based on description)
        desc_counts = df["description"].value_counts()
        df["merchant_frequency"] = df["description"].map(desc_counts).fillna(1)

        # Days since previous transaction
        dates = pd.to_datetime(df["transaction_date"], errors="coerce")
        df["days_since_prev"] = dates.diff().dt.days.fillna(0)

        return df

    def get_feature_columns(self) -> list:
        """Return the list of feature column names for ML input."""
        numerical = [
            "amount", "log_amount", "amount_zscore",
            "rolling_mean_7", "rolling_std_7", "rolling_mean_30",
            "amount_percentile", "is_round_amount",
        ]
        temporal = [
            "day_of_week", "day_of_month", "month", "quarter",
            "is_weekend", "is_month_start", "is_month_end",
            "dow_sin", "dow_cos", "month_sin", "month_cos",
        ]
        text = [
            "desc_length", "desc_word_count", "desc_has_number", "desc_is_upper",
        ]
        behavioral = [
            "is_debit", "merchant_frequency", "days_since_prev",
        ]
        keyword_cols = [
            "kw_atm", "kw_transfer", "kw_upi", "kw_neft", "kw_salary",
            "kw_grocery", "kw_food", "kw_restaurant", "kw_uber",
            "kw_amazon", "kw_netflix", "kw_insurance", "kw_hospital",
            "kw_pharmacy", "kw_rent", "kw_electric", "kw_gas", "kw_water",
        ]
        return numerical + temporal + text + behavioral + keyword_cols
