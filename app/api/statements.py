"""
Statements API — Upload, retrieve, and process bank statements.
"""

import os
import uuid
import shutil
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from app.database import get_db
from app.config import settings
from app.models.statement import Statement
from app.models.transaction import Transaction
from app.models.user import User
from app.schemas.statement import StatementResponse
from app.schemas.transaction import TransactionResponse
from app.utils.validators import validate_file_type, get_file_type, validate_file_size
from app.utils.helpers import safe_filename
from app.services.document_processor import DocumentProcessor
from app.services.text_extractor import TextExtractor
from app.services.transaction_parser import TransactionParser
from app.services.classifier import ClassifierService
from app.services.anomaly_detector import AnomalyDetectionService
from app.utils.logger import api_logger

logger = api_logger
router = APIRouter()

# ── Service instances ────────────────────────────────────
doc_processor = DocumentProcessor()
text_extractor = TextExtractor()
txn_parser = TransactionParser()
classifier_service = ClassifierService()
anomaly_service = AnomalyDetectionService()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Background processing task
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def process_statement_async(statement_id: str, file_path: str,
                            file_type: str, db_url: str):
    """
    Background task: extract, parse, classify, and detect anomalies.
    """
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        statement = db.query(Statement).filter(
            Statement.statement_id == statement_id
        ).first()
        if not statement:
            return

        statement.status = "processing"
        db.commit()

        # ── Step 1: Extract text / data ───────────────────
        result = doc_processor.process_file(file_path)

        # ── Step 2: Parse transactions ────────────────────
        transactions_raw = []
        if result["text"]:
            cleaned = text_extractor.clean_text(result["text"])
            transactions_raw = txn_parser.parse_transactions(cleaned)
            stmt_info = txn_parser.extract_statement_info(result["text"])
            if stmt_info.get("bank_name"):
                statement.bank_name = stmt_info["bank_name"]
            if stmt_info.get("period_start"):
                statement.statement_period_start = stmt_info["period_start"]
            if stmt_info.get("period_end"):
                statement.statement_period_end = stmt_info["period_end"]
        elif result["dataframe"] is not None:
            transactions_raw = txn_parser.parse_dataframe(result["dataframe"])

        if not transactions_raw:
            statement.status = "completed"
            statement.total_transactions = "0"
            statement.processed_at = datetime.utcnow()
            db.commit()
            return

        # ── Step 3: Classify ──────────────────────────────
        transactions_classified = classifier_service.classify_transactions(transactions_raw)

        # ── Step 4: Detect anomalies ──────────────────────
        transactions_final = anomaly_service.detect_anomalies(transactions_classified)

        # ── Step 5: Save to DB ────────────────────────────
        for txn in transactions_final:
            db_txn = Transaction(
                transaction_id=str(uuid.uuid4()),
                statement_id=statement_id,
                transaction_date=txn["transaction_date"],
                description=txn["description"],
                amount=txn["amount"],
                transaction_type=txn["transaction_type"],
                balance=txn.get("balance"),
                category=txn.get("category"),
                merchant_name=txn.get("merchant_name"),
                is_anomaly=txn.get("is_anomaly", False),
                anomaly_score=txn.get("anomaly_score"),
                confidence_score=txn.get("confidence_score"),
                raw_text=txn.get("raw_text"),
            )
            db.add(db_txn)

        statement.status = "completed"
        statement.total_transactions = str(len(transactions_final))
        statement.processed_at = datetime.utcnow()
        db.commit()

        logger.info(
            f"Statement {statement_id} processed: "
            f"{len(transactions_final)} transactions"
        )

    except Exception as e:
        logger.error(f"Processing failed for {statement_id}: {e}")
        statement = db.query(Statement).filter(
            Statement.statement_id == statement_id
        ).first()
        if statement:
            statement.status = "failed"
            statement.error_message = str(e)
            db.commit()
    finally:
        db.close()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# API Endpoints
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@router.post("/upload", response_model=StatementResponse)
async def upload_statement(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Form(...),
    db: Session = Depends(get_db),
):
    """
    Upload a bank statement file for processing.

    Accepts PDF, CSV, Excel, and image files.
    Processing happens asynchronously in the background.
    """
    # Validate file
    if not validate_file_type(file.filename):
        raise HTTPException(400, "Unsupported file type. Use PDF, CSV, Excel, or image files.")

    # Ensure user exists (create if not)
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        user = User(user_id=user_id, email=f"{user_id}@placeholder.com", password_hash="none")
        db.add(user)
        db.commit()

    # Save file
    filename = safe_filename(file.filename)
    file_path = os.path.join(settings.UPLOAD_DIR, filename)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Create statement record
    statement = Statement(
        statement_id=str(uuid.uuid4()),
        user_id=user_id,
        file_name=file.filename,
        file_path=file_path,
        file_type=get_file_type(file.filename),
        status="pending",
    )
    db.add(statement)
    db.commit()
    db.refresh(statement)

    # Trigger async processing
    background_tasks.add_task(
        process_statement_async,
        statement.statement_id,
        file_path,
        statement.file_type,
        settings.DATABASE_URL,
    )

    logger.info(f"Statement uploaded: {statement.statement_id} ({file.filename})")
    return statement


@router.get("/{statement_id}", response_model=StatementResponse)
async def get_statement(statement_id: str, db: Session = Depends(get_db)):
    """Get statement details and processing status."""
    statement = db.query(Statement).filter(
        Statement.statement_id == statement_id
    ).first()
    if not statement:
        raise HTTPException(404, "Statement not found")
    return statement


@router.get("/{statement_id}/transactions")
async def get_statement_transactions(
    statement_id: str,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
):
    """Get transactions for a specific statement."""
    statement = db.query(Statement).filter(
        Statement.statement_id == statement_id
    ).first()
    if not statement:
        raise HTTPException(404, "Statement not found")

    total = db.query(Transaction).filter(
        Transaction.statement_id == statement_id
    ).count()

    transactions = db.query(Transaction).filter(
        Transaction.statement_id == statement_id
    ).order_by(Transaction.transaction_date.desc()).offset(skip).limit(limit).all()

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "transactions": [TransactionResponse.model_validate(t) for t in transactions],
    }


@router.get("")
async def list_statements(
    user_id: str,
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
):
    """List all statements for a user."""
    total = db.query(Statement).filter(Statement.user_id == user_id).count()
    statements = db.query(Statement).filter(
        Statement.user_id == user_id
    ).order_by(Statement.uploaded_at.desc()).offset(skip).limit(limit).all()

    return {
        "total": total,
        "statements": [StatementResponse.model_validate(s) for s in statements],
    }
