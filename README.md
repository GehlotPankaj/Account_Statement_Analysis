# Account Statement Analysis System

> **ML-powered financial statement analysis** — Automatically process, analyze, and extract insights from bank account statements using advanced machine learning.

## Features

- **Multi-format Ingestion**: PDF, CSV, Excel, Image (OCR) support
- **ML Transaction Classification**: Auto-categorize transactions into 18 categories
- **Anomaly Detection**: Flag suspicious or unusual transactions
- **Spending Predictions**: Forecast future spending patterns
- **Pattern Analysis**: Identify recurring payments, trends, and insights
- **REST API**: Full-featured FastAPI backend with OpenAPI docs
- **Web Dashboard**: Interactive visualization with charts and analytics

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI, Python 3.10+ |
| ML Models | scikit-learn, XGBoost |
| NLP | spaCy, TF-IDF |
| OCR | Tesseract (pytesseract) |
| Database | SQLite (SQLAlchemy ORM) |
| Frontend | Vanilla JS, Chart.js |

## Quick Start

```bash
# 1. Clone and navigate
cd account_statement_analysis

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment config
copy .env.example .env     # Windows
# cp .env.example .env     # Linux/Mac

# 5. Generate sample data & train models
python scripts/seed_data.py

# 6. Run the server
uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) for the dashboard, or [http://localhost:8000/docs](http://localhost:8000/docs) for API documentation.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/statements/upload` | Upload a bank statement |
| GET | `/api/v1/statements/{id}` | Get statement details |
| GET | `/api/v1/statements/{id}/transactions` | List statement transactions |
| GET | `/api/v1/transactions` | Filter/search transactions |
| PATCH | `/api/v1/transactions/{id}` | Update transaction category |
| GET | `/api/v1/analytics/spending` | Spending breakdown |
| GET | `/api/v1/analytics/patterns` | Spending patterns |
| GET | `/api/v1/analytics/anomalies` | Detected anomalies |
| GET | `/api/v1/analytics/merchants` | Merchant analysis |
| POST | `/api/v1/predictions/forecast` | Spending forecast |
| GET | `/api/v1/predictions/budget` | Budget recommendations |

## Project Structure

```
account_statement_analysis/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Configuration
│   ├── database.py          # Database setup
│   ├── models/              # SQLAlchemy ORM models
│   ├── schemas/             # Pydantic schemas
│   ├── api/                 # REST API routes
│   ├── services/            # Business logic
│   ├── ml/                  # ML models & training
│   └── utils/               # Utilities
├── frontend/                # Web dashboard
├── tests/                   # Test suite
├── scripts/                 # Setup & seed scripts
└── data/                    # Data directories
```

## Testing

```bash
python -m pytest tests/ -v
```

## License

MIT
