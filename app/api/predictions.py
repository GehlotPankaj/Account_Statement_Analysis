"""
Predictions API — Spending forecasts and budget recommendations.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional

from app.database import get_db
from app.models.transaction import Transaction
from app.models.statement import Statement
from app.services.predictor import PredictorService
from app.utils.logger import api_logger

logger = api_logger
router = APIRouter()

predictor_service = PredictorService()


class ForecastRequest(BaseModel):
    user_id: str
    months: int = 1


def _get_user_transactions(user_id: str, db: Session) -> list:
    """Fetch all transactions for a user as dicts."""
    stmt_ids = [
        s.statement_id for s in
        db.query(Statement.statement_id).filter(Statement.user_id == user_id).all()
    ]
    if not stmt_ids:
        return []

    txns = db.query(Transaction).filter(
        Transaction.statement_id.in_(stmt_ids)
    ).order_by(Transaction.transaction_date).all()

    return [
        {
            "transaction_date": t.transaction_date,
            "description": t.description,
            "amount": float(t.amount),
            "transaction_type": t.transaction_type,
            "category": t.category,
            "merchant_name": t.merchant_name,
        }
        for t in txns
    ]


@router.post("/forecast")
async def forecast_spending(
    request: ForecastRequest,
    db: Session = Depends(get_db),
):
    """
    Forecast spending for the next N months.
    Uses ML time-series model trained on user's historical data.
    """
    transactions = _get_user_transactions(request.user_id, db)
    if not transactions:
        return {
            "message": "No transaction history available for forecasting",
            "predicted_total": 0,
            "by_category": {},
        }

    return predictor_service.forecast_spending(
        transactions, months=request.months
    )


@router.get("/budget")
async def get_budget_recommendations(
    user_id: str = Query(...),
    db: Session = Depends(get_db),
):
    """
    Get personalized budget recommendations based on spending history.
    Analyzes current spending vs. recommended allocation.
    """
    transactions = _get_user_transactions(user_id, db)
    if not transactions:
        return {
            "message": "No transaction history available",
            "recommendations": [],
        }

    recommendations = predictor_service.get_budget_recommendations(transactions)
    return {"recommendations": recommendations}


@router.get("/recurring")
async def get_recurring_payments(
    user_id: str = Query(...),
    db: Session = Depends(get_db),
):
    """
    Identify recurring payments (subscriptions, bills, etc).
    Detects regular patterns based on amount and date intervals.
    """
    transactions = _get_user_transactions(user_id, db)
    if not transactions:
        return {"recurring_payments": []}

    recurring = predictor_service.get_recurring_payments(transactions)
    return {"recurring_payments": recurring}
