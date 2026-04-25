"""
Transaction ORM model — individual financial transactions extracted from statements.
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    Column, String, Text, Date, DateTime, Float, Boolean,
    ForeignKey, Enum, Index, Numeric,
)
from sqlalchemy.orm import relationship
from app.database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    statement_id = Column(String(36), ForeignKey("statements.statement_id"), nullable=False, index=True)

    # Core transaction data
    transaction_date = Column(Date, nullable=False, index=True)
    description = Column(Text, nullable=False)
    amount = Column(Numeric(15, 2), nullable=False)
    transaction_type = Column(
        Enum("debit", "credit", name="txn_type_enum"),
        nullable=False,
    )
    balance = Column(Numeric(15, 2), nullable=True)

    # ML-enriched fields
    category = Column(String(100), nullable=True, index=True)
    sub_category = Column(String(100), nullable=True)
    merchant_name = Column(String(255), nullable=True, index=True)

    # Flags
    is_recurring = Column(Boolean, default=False)
    is_anomaly = Column(Boolean, default=False)
    anomaly_score = Column(Float, nullable=True)
    confidence_score = Column(Float, nullable=True)

    # Metadata
    raw_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    statement = relationship("Statement", back_populates="transactions")

    # Composite indexes for common queries
    __table_args__ = (
        Index("ix_txn_user_date", "statement_id", "transaction_date"),
        Index("ix_txn_category_date", "category", "transaction_date"),
    )

    def __repr__(self):
        return (
            f"<Transaction(id={self.transaction_id}, "
            f"date={self.transaction_date}, amount={self.amount}, "
            f"category={self.category})>"
        )
