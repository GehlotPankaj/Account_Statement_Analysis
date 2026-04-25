"""
Transactions API — List, filter, and update transactions.
"""

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import and_

from app.database import get_db
from app.models.transaction import Transaction
from app.schemas.transaction import TransactionResponse, TransactionUpdate
from app.utils.logger import api_logger

logger = api_logger
router = APIRouter()


@router.get("")
async def list_transactions(
    user_id: str = Query(..., description="User ID"),
    start_date: Optional[date] = Query(None, description="Filter from date"),
    end_date: Optional[date] = Query(None, description="Filter to date"),
    category: Optional[str] = Query(None, description="Filter by category"),
    transaction_type: Optional[str] = Query(None, description="debit or credit"),
    min_amount: Optional[float] = Query(None, description="Minimum amount"),
    max_amount: Optional[float] = Query(None, description="Maximum amount"),
    is_anomaly: Optional[bool] = Query(None, description="Filter anomalies"),
    merchant: Optional[str] = Query(None, description="Filter by merchant name"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    """
    List transactions with flexible filtering.
    Supports date range, category, amount range, anomaly status, and merchant filters.
    """
    from app.models.statement import Statement

    # Get user's statement IDs
    stmt_ids = [
        s.statement_id for s in
        db.query(Statement.statement_id).filter(Statement.user_id == user_id).all()
    ]
    if not stmt_ids:
        return {"total": 0, "skip": skip, "limit": limit, "transactions": []}

    # Build query
    query = db.query(Transaction).filter(Transaction.statement_id.in_(stmt_ids))

    # Apply filters
    if start_date:
        query = query.filter(Transaction.transaction_date >= start_date)
    if end_date:
        query = query.filter(Transaction.transaction_date <= end_date)
    if category:
        query = query.filter(Transaction.category == category.upper())
    if transaction_type:
        query = query.filter(Transaction.transaction_type == transaction_type.lower())
    if min_amount is not None:
        query = query.filter(Transaction.amount >= min_amount)
    if max_amount is not None:
        query = query.filter(Transaction.amount <= max_amount)
    if is_anomaly is not None:
        query = query.filter(Transaction.is_anomaly == is_anomaly)
    if merchant:
        query = query.filter(Transaction.merchant_name.ilike(f"%{merchant}%"))

    total = query.count()
    transactions = query.order_by(
        Transaction.transaction_date.desc()
    ).offset(skip).limit(limit).all()

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "transactions": [TransactionResponse.model_validate(t) for t in transactions],
    }


@router.get("/{transaction_id}")
async def get_transaction(transaction_id: str, db: Session = Depends(get_db)):
    """Get a single transaction by ID."""
    txn = db.query(Transaction).filter(
        Transaction.transaction_id == transaction_id
    ).first()
    if not txn:
        raise HTTPException(404, "Transaction not found")
    return TransactionResponse.model_validate(txn)


@router.patch("/{transaction_id}")
async def update_transaction(
    transaction_id: str,
    updates: TransactionUpdate,
    db: Session = Depends(get_db),
):
    """
    Update transaction fields (user corrections for category, merchant, etc).
    """
    txn = db.query(Transaction).filter(
        Transaction.transaction_id == transaction_id
    ).first()
    if not txn:
        raise HTTPException(404, "Transaction not found")

    update_data = updates.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(txn, field, value)

    db.commit()
    db.refresh(txn)

    logger.info(f"Transaction {transaction_id} updated: {update_data}")
    return TransactionResponse.model_validate(txn)


@router.get("/summary/categories")
async def get_category_summary(
    user_id: str = Query(...),
    db: Session = Depends(get_db),
):
    """Get transaction count and total per category."""
    from app.models.statement import Statement
    from sqlalchemy import func

    stmt_ids = [
        s.statement_id for s in
        db.query(Statement.statement_id).filter(Statement.user_id == user_id).all()
    ]

    if not stmt_ids:
        return {"categories": []}

    results = db.query(
        Transaction.category,
        func.count(Transaction.transaction_id).label("count"),
        func.sum(Transaction.amount).label("total"),
    ).filter(
        Transaction.statement_id.in_(stmt_ids),
        Transaction.transaction_type == "debit",
    ).group_by(Transaction.category).all()

    categories = [
        {
            "category": r.category or "OTHER",
            "count": r.count,
            "total": round(float(r.total or 0), 2),
        }
        for r in results
    ]

    return {"categories": sorted(categories, key=lambda x: x["total"], reverse=True)}
