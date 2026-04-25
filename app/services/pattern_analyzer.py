"""
Pattern Analyzer Service
Analyzes spending patterns, trends, recurring payments, and generates insights.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import date, timedelta
from collections import defaultdict

from app.utils.logger import app_logger
from app.utils.helpers import calculate_percentage

logger = app_logger


class PatternAnalyzer:
    """
    Analyzes financial transaction patterns and generates insights.

    Provides:
    - Spending breakdown by category & merchant
    - Weekly / monthly trends
    - Recurring payment identification
    - Top merchants analysis
    - Spending velocity tracking
    """

    def analyze_spending(self, transactions: List[dict],
                         period: str = "monthly") -> dict:
        """
        Generate a comprehensive spending breakdown.

        Args:
            transactions: List of transaction dicts.
            period: "daily", "weekly", or "monthly".

        Returns:
            Spending analysis dict.
        """
        df = pd.DataFrame(transactions)
        if df.empty:
            return {"total_spent": 0, "total_income": 0, "breakdown": []}

        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])

        debits = df[df["transaction_type"] == "debit"]
        credits = df[df["transaction_type"] == "credit"]

        total_spent = float(debits["amount"].sum())
        total_income = float(credits["amount"].sum())

        # Category breakdown
        breakdown = []
        if "category" in debits.columns and not debits.empty:
            cat_groups = debits.groupby("category")["amount"].agg(["sum", "count"])
            for cat, row in cat_groups.iterrows():
                breakdown.append({
                    "category": str(cat) if cat else "OTHER",
                    "total_amount": round(float(row["sum"]), 2),
                    "transaction_count": int(row["count"]),
                    "percentage": calculate_percentage(float(row["sum"]), total_spent),
                })
            breakdown.sort(key=lambda x: x["total_amount"], reverse=True)

        # Time-series trend
        trend = self._compute_trend(debits, period)

        return {
            "period": period,
            "total_spent": round(total_spent, 2),
            "total_income": round(total_income, 2),
            "net_savings": round(total_income - total_spent, 2),
            "savings_rate": round(
                (total_income - total_spent) / max(total_income, 1) * 100, 2
            ),
            "avg_transaction": round(
                total_spent / max(len(debits), 1), 2
            ),
            "breakdown": breakdown,
            "trend": trend,
        }

    def analyze_patterns(self, transactions: List[dict]) -> dict:
        """
        Detect spending patterns and generate insights.
        """
        df = pd.DataFrame(transactions)
        if df.empty:
            return {"insights": [], "patterns": []}

        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])

        insights = []
        patterns = []

        debits = df[df["transaction_type"] == "debit"]

        # ── Day-of-week patterns ──────────────────────────
        if not debits.empty:
            dow_spending = debits.groupby(debits["transaction_date"].dt.dayofweek)["amount"].sum()
            peak_day = int(dow_spending.idxmax())
            day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            insights.append({
                "type": "peak_day",
                "message": f"Highest spending day: {day_names[peak_day]}",
                "value": round(float(dow_spending.max()), 2),
            })

            # Weekend vs weekday
            weekend = debits[debits["transaction_date"].dt.dayofweek >= 5]["amount"].sum()
            weekday = debits[debits["transaction_date"].dt.dayofweek < 5]["amount"].sum()
            if weekend > 0 and weekday > 0:
                ratio = float(weekend) / float(weekday) * 5 / 2  # Normalize by number of days
                insights.append({
                    "type": "weekend_spending",
                    "message": f"Weekend spending is {ratio:.1f}x your weekday average",
                    "value": round(ratio, 2),
                })

        # ── Month-end surge detection ─────────────────────
        if not debits.empty:
            early = debits[debits["transaction_date"].dt.day <= 10]["amount"].sum()
            late = debits[debits["transaction_date"].dt.day >= 25]["amount"].sum()
            total = debits["amount"].sum()
            if total > 0:
                late_pct = float(late) / float(total) * 100
                if late_pct > 35:
                    insights.append({
                        "type": "month_end_surge",
                        "message": f"{late_pct:.0f}% of spending happens after the 25th",
                        "value": round(late_pct, 2),
                    })

        # ── Large transaction detection ───────────────────
        if not debits.empty:
            mean_amount = debits["amount"].mean()
            large = debits[debits["amount"] > mean_amount * 3]
            if len(large) > 0:
                patterns.append({
                    "type": "large_transactions",
                    "count": len(large),
                    "total_amount": round(float(large["amount"].sum()), 2),
                    "description": f"{len(large)} transactions over 3x your average",
                })

        # ── Top spending categories ───────────────────────
        if "category" in debits.columns and not debits.empty:
            top_cats = debits.groupby("category")["amount"].sum().nlargest(3)
            for cat, amount in top_cats.items():
                pct = calculate_percentage(float(amount), float(debits["amount"].sum()))
                insights.append({
                    "type": "top_category",
                    "message": f"{cat}: {pct}% of total spending (${amount:.2f})",
                    "value": round(pct, 2),
                })

        return {
            "insights": insights,
            "patterns": patterns,
            "total_transactions": len(df),
            "date_range": {
                "start": str(df["transaction_date"].min().date()),
                "end": str(df["transaction_date"].max().date()),
            } if not df.empty else None,
        }

    def analyze_merchants(self, transactions: List[dict]) -> dict:
        """
        Analyze spending by merchant.
        """
        df = pd.DataFrame(transactions)
        if df.empty:
            return {"merchants": []}

        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        debits = df[df["transaction_type"] == "debit"]

        merchant_col = "merchant_name" if "merchant_name" in debits.columns else "description"
        if merchant_col not in debits.columns or debits.empty:
            return {"merchants": []}

        groups = debits.groupby(merchant_col).agg(
            total_spent=("amount", "sum"),
            count=("amount", "count"),
            avg_amount=("amount", "mean"),
            max_amount=("amount", "max"),
        ).reset_index()

        groups = groups.sort_values("total_spent", ascending=False)

        merchants = []
        total_all = float(debits["amount"].sum())
        for _, row in groups.head(20).iterrows():
            merchants.append({
                "merchant": str(row[merchant_col]),
                "total_spent": round(float(row["total_spent"]), 2),
                "transaction_count": int(row["count"]),
                "avg_amount": round(float(row["avg_amount"]), 2),
                "max_amount": round(float(row["max_amount"]), 2),
                "percentage": calculate_percentage(float(row["total_spent"]), total_all),
            })

        return {
            "merchants": merchants,
            "total_unique_merchants": len(groups),
            "total_spent": round(total_all, 2),
        }

    def _compute_trend(self, df: pd.DataFrame, period: str) -> list:
        """Compute spending trend over time."""
        if df.empty:
            return []

        if period == "daily":
            grouped = df.groupby(df["transaction_date"].dt.date)["amount"].sum()
        elif period == "weekly":
            grouped = df.groupby(df["transaction_date"].dt.to_period("W"))["amount"].sum()
        else:  # monthly
            grouped = df.groupby(df["transaction_date"].dt.to_period("M"))["amount"].sum()

        trend = []
        for period_label, amount in grouped.items():
            trend.append({
                "period": str(period_label),
                "amount": round(float(amount), 2),
            })

        return trend
