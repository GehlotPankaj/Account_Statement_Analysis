"""
Configuration management for Account Statement Analysis System.
Uses pydantic-settings to load from .env file with type validation.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # ── Project Paths ──────────────────────────────────────
    BASE_DIR: str = str(Path(__file__).resolve().parent.parent)

    # ── Database ───────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./data/statements.db"

    # ── Security ───────────────────────────────────────────
    SECRET_KEY: str = "dev-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # ── File Storage ───────────────────────────────────────
    UPLOAD_DIR: str = "data/raw"
    MAX_FILE_SIZE: int = 10_485_760  # 10 MB

    # ── API ────────────────────────────────────────────────
    API_V1_PREFIX: str = "/api/v1"

    # ── ML Models ──────────────────────────────────────────
    MODEL_PATH: str = "app/static/models"
    CLASSIFICATION_THRESHOLD: float = 0.7
    ANOMALY_THRESHOLD: float = 0.5

    # ── Tesseract OCR ──────────────────────────────────────
    TESSERACT_CMD: str = "tesseract"

    # ── Application ────────────────────────────────────────
    APP_NAME: str = "Account Statement Analysis API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()

# Ensure critical directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.MODEL_PATH, exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("data/training", exist_ok=True)
os.makedirs("data/sample", exist_ok=True)
