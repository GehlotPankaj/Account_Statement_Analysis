"""
Pydantic schemas for Transaction request/response validation.
"""

from datetime import date, datetime
from typing import Optional, List
from pydantic import BaseModel


class TransactionCreate(BaseModel):
    """Schema for creating a transaction record."""
    statement_id: str
    transaction_date: date
    description: str
    amount: float
    transaction_type: str  # "debit" or "credit"
    balance: Optional[float] = None
    category: Optional[str] = None
    merchant_name: Optional[str] = None


class TransactionResponse(BaseModel):
    """Schema for transaction API response."""
    transaction_id: str
    statement_id: str
    transaction_date: date
    description: str
    amount: float
    transaction_type: str
    balance: Optional[float] = None
    category: Optional[str] = None
    sub_category: Optional[str] = None
    merchant_name: Optional[str] = None
    is_recurring: bool = False
    is_anomaly: bool = False
    anomaly_score: Optional[float] = None
    confidence_score: Optional[float] = None
    created_at: datetime

    class Config:
        from_attributes = True


class TransactionUpdate(BaseModel):
    """Schema for updating a transaction (user corrections)."""
    category: Optional[str] = None
    sub_category: Optional[str] = None
    merchant_name: Optional[str] = None
    is_recurring: Optional[bool] = None


class TransactionListResponse(BaseModel):
    """Paginated list of transactions."""
    total: int
    skip: int
    limit: int
    transactions: List[TransactionResponse]


class SpendingBreakdown(BaseModel):
    """Spending by category."""
    category: str
    total_amount: float
    transaction_count: int
    percentage: float


class SpendingAnalysis(BaseModel):
    """Full spending analysis response."""
    period: str
    total_spent: float
    total_income: float
    net_savings: float
    breakdown: List[SpendingBreakdown]


class AnomalyResponse(BaseModel):
    """Anomaly detection result."""
    transaction_id: str
    transaction_date: date
    description: str
    amount: float
    anomaly_score: float
    explanation: str


class ForecastResponse(BaseModel):
    """Spending forecast result."""
    period: str
    predicted_total: float
    confidence_lower: float
    confidence_upper: float
    by_category: dict


class BudgetRecommendation(BaseModel):
    """Budget recommendation for a category."""
    category: str
    current_avg_spending: float
    recommended_budget: float
    potential_savings: float
    suggestion: str
