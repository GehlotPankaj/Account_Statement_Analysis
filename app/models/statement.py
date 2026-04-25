"""
Statement ORM model — represents an uploaded bank statement file.
"""

import uuid
from datetime import datetime

from sqlalchemy import Column, String, Text, Date, DateTime, ForeignKey, Enum
from sqlalchemy.orm import relationship
from app.database import Base


class Statement(Base):
    __tablename__ = "statements"

    statement_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)

    # File metadata
    file_name = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    file_type = Column(
        Enum("pdf", "csv", "excel", "image", name="file_type_enum"),
        nullable=False,
    )

    # Bank / account info (extracted)
    bank_name = Column(String(255), nullable=True)
    account_type = Column(String(100), nullable=True)
    account_number_masked = Column(String(50), nullable=True)

    # Statement period
    statement_period_start = Column(Date, nullable=True)
    statement_period_end = Column(Date, nullable=True)

    # Processing status
    status = Column(
        Enum("pending", "processing", "completed", "failed", name="status_enum"),
        default="pending",
        nullable=False,
    )
    error_message = Column(Text, nullable=True)
    total_transactions = Column(String(10), nullable=True)

    # Timestamps
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime, nullable=True)

    # Relationships
    transactions = relationship("Transaction", back_populates="statement", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Statement(id={self.statement_id}, file={self.file_name}, status={self.status})>"
