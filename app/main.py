"""
Account Statement Analysis API
FastAPI application entry point with CORS, routers, and static file serving.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.api import statements, transactions, analytics, predictions
from app.database import engine, Base
from app.config import settings
from app.utils.logger import app_logger

logger = app_logger

# ── Create database tables ──────────────────────────────
Base.metadata.create_all(bind=engine)

# ── FastAPI Application ─────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "ML-powered financial statement analysis system. "
        "Upload bank statements, auto-classify transactions, "
        "detect anomalies, and get spending predictions."
    ),
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS Middleware ─────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API Routers ─────────────────────────────────────────
app.include_router(
    statements.router,
    prefix=f"{settings.API_V1_PREFIX}/statements",
    tags=["Statements"],
)
app.include_router(
    transactions.router,
    prefix=f"{settings.API_V1_PREFIX}/transactions",
    tags=["Transactions"],
)
app.include_router(
    analytics.router,
    prefix=f"{settings.API_V1_PREFIX}/analytics",
    tags=["Analytics"],
)
app.include_router(
    predictions.router,
    prefix=f"{settings.API_V1_PREFIX}/predictions",
    tags=["Predictions"],
)

# ── Static Files (Frontend) ────────────────────────────
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "static")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


# ── Root & Health Endpoints ─────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    """Serve the frontend dashboard."""
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "message": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    from app.ml.inference.model_server import model_server

    return {
        "status": "healthy",
        "version": settings.APP_VERSION,
        "models": model_server.health_check(),
    }


@app.on_event("startup")
async def startup_event():
    """Application startup tasks."""
    logger.info(f"[START] {settings.APP_NAME} v{settings.APP_VERSION} starting up")
    logger.info(f"   Database: {settings.DATABASE_URL}")
    logger.info(f"   Models:   {settings.MODEL_PATH}")
    logger.info(f"   Uploads:  {settings.UPLOAD_DIR}")

    # Ensure data directories exist
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.MODEL_PATH, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown tasks."""
    logger.info("Application shutting down")
