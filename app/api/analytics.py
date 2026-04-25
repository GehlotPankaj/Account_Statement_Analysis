"""
Analytics API — Spending analysis, patterns, anomalies, merchant insights.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.transaction import Transaction
from app.models.statement import Statement
from app.schemas.transaction import TransactionResponse
from app.services.pattern_analyzer import PatternAnalyzer
from app.services.anomaly_detector import AnomalyDetectionService
from app.utils.logger import api_logger

logger = api_logger
router = APIRouter()

pattern_analyzer = PatternAnalyzer()
anomaly_service = AnomalyDetectionService()


def _get_user_transactions(user_id: str, db: Session) -> list:
    """Helper: fetch all transactions for a user as dicts."""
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
            "transaction_id": t.transaction_id,
            "transaction_date": t.transaction_date,
            "description": t.description,
            "amount": float(t.amount),
            "transaction_type": t.transaction_type,
            "balance": float(t.balance) if t.balance else None,
            "category": t.category,
            "merchant_name": t.merchant_name,
            "is_anomaly": t.is_anomaly,
            "anomaly_score": t.anomaly_score,
        }
        for t in txns
    ]


@router.get("/spending")
async def get_spending_analysis(
    user_id: str = Query(...),
    period: str = Query("monthly", regex="^(daily|weekly|monthly)$"),
    db: Session = Depends(get_db),
):
    """
    Get spending breakdown by category with trends.

    Periods: daily, weekly, monthly
    """
    transactions = _get_user_transactions(user_id, db)
    if not transactions:
        return {
            "period": period,
            "total_spent": 0,
            "total_income": 0,
            "net_savings": 0,
            "breakdown": [],
            "trend": [],
        }

    return pattern_analyzer.analyze_spending(transactions, period=period)


@router.get("/patterns")
async def get_spending_patterns(
    user_id: str = Query(...),
    db: Session = Depends(get_db),
):
    """
    Detect spending patterns and generate insights.
    Includes day-of-week analysis, month-end surge detection, etc.
    """
    transactions = _get_user_transactions(user_id, db)
    return pattern_analyzer.analyze_patterns(transactions)


@router.get("/anomalies")
async def get_anomalies(
    user_id: str = Query(...),
    db: Session = Depends(get_db),
):
    """
    Get detected anomalies with explanations.
    """
    transactions = _get_user_transactions(user_id, db)
    anomalous = [t for t in transactions if t.get("is_anomaly")]

    results = []
    for txn in anomalous:
        explanation = anomaly_service.explain_anomaly(txn)
        results.append({
            "transaction_id": txn["transaction_id"],
            "transaction_date": str(txn["transaction_date"]),
            "description": txn["description"],
            "amount": txn["amount"],
            "anomaly_score": txn.get("anomaly_score", 0),
            "explanation": explanation,
        })

    summary = anomaly_service.get_anomaly_summary(transactions)

    return {
        "total_transactions": len(transactions),
        "anomaly_count": len(results),
        "anomaly_rate": summary.get("anomaly_rate", 0),
        "anomalies": results,
    }


@router.get("/merchants")
async def get_merchant_analysis(
    user_id: str = Query(...),
    db: Session = Depends(get_db),
):
    """
    Analyze spending by merchant — top merchants, frequency, averages.
    """
    transactions = _get_user_transactions(user_id, db)
    return pattern_analyzer.analyze_merchants(transactions)
