"""
Pydantic schemas for Statement request/response validation.
"""

from datetime import date, datetime
from typing import Optional, List
from pydantic import BaseModel, Field


class StatementCreate(BaseModel):
    """Schema for creating a new statement record."""
    user_id: str
    file_name: str
    file_path: str
    file_type: str = Field(..., pattern="^(pdf|csv|excel|image)$")


class StatementResponse(BaseModel):
    """Schema for statement API response."""
    statement_id: str
    user_id: str
    file_name: str
    file_type: str
    bank_name: Optional[str] = None
    account_type: Optional[str] = None
    statement_period_start: Optional[date] = None
    statement_period_end: Optional[date] = None
    status: str
    total_transactions: Optional[str] = None
    error_message: Optional[str] = None
    uploaded_at: datetime
    processed_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class StatementListResponse(BaseModel):
    """Paginated list of statements."""
    total: int
    statements: List[StatementResponse]
