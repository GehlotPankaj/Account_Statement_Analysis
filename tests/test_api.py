"""
API Integration Tests — tests the REST API endpoints via FastAPI TestClient.
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app

client = TestClient(app)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Health & Root
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestHealthEndpoints:
    """Test health and root endpoints."""

    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "models" in data
        assert "version" in data

    def test_root_endpoint(self):
        response = client.get("/")
        assert response.status_code == 200


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Statements API
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestStatementsAPI:
    """Test statement upload and retrieval."""

    def test_list_statements_empty(self):
        response = client.get("/api/v1/statements?user_id=test-user-999")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["statements"] == []

    def test_upload_csv_file(self):
        csv_content = b"Date,Description,Debit,Credit,Balance\n01/15/2024,AMAZON,45.67,,954.33\n"
        response = client.post(
            "/api/v1/statements/upload",
            files={"file": ("test_statement.csv", csv_content, "text/csv")},
            data={"user_id": "test-user-api"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["file_name"] == "test_statement.csv"
        assert data["status"] in ["pending", "processing", "completed"]
        assert data["statement_id"]

    def test_upload_invalid_file_type(self):
        response = client.post(
            "/api/v1/statements/upload",
            files={"file": ("test.exe", b"not a statement", "application/octet-stream")},
            data={"user_id": "test-user-api"},
        )
        assert response.status_code == 400

    def test_get_nonexistent_statement(self):
        response = client.get("/api/v1/statements/nonexistent-id")
        assert response.status_code == 404


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Transactions API
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestTransactionsAPI:
    """Test transaction listing and filtering."""

    def test_list_transactions_empty(self):
        response = client.get("/api/v1/transactions?user_id=test-user-empty")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0

    def test_list_with_filters(self):
        response = client.get(
            "/api/v1/transactions?user_id=demo-user&category=GROCERIES&limit=5"
        )
        assert response.status_code == 200
        data = response.json()
        assert "transactions" in data

    def test_get_nonexistent_transaction(self):
        response = client.get("/api/v1/transactions/nonexistent-id")
        assert response.status_code == 404


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Analytics API
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestAnalyticsAPI:
    """Test analytics endpoints."""

    def test_spending_analysis(self):
        response = client.get("/api/v1/analytics/spending?user_id=demo-user")
        assert response.status_code == 200
        data = response.json()
        assert "total_spent" in data
        assert "trend" in data

    def test_spending_patterns(self):
        response = client.get("/api/v1/analytics/patterns?user_id=demo-user")
        assert response.status_code == 200
        data = response.json()
        assert "insights" in data

    def test_anomalies(self):
        response = client.get("/api/v1/analytics/anomalies?user_id=demo-user")
        assert response.status_code == 200
        data = response.json()
        assert "anomaly_count" in data

    def test_merchants(self):
        response = client.get("/api/v1/analytics/merchants?user_id=demo-user")
        assert response.status_code == 200


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Predictions API
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestPredictionsAPI:
    """Test prediction endpoints."""

    def test_forecast(self):
        response = client.post(
            "/api/v1/predictions/forecast",
            json={"user_id": "demo-user", "months": 1},
        )
        assert response.status_code == 200

    def test_budget_recommendations(self):
        response = client.get("/api/v1/predictions/budget?user_id=demo-user")
        assert response.status_code == 200
        data = response.json()
        assert "recommendations" in data

    def test_recurring_payments(self):
        response = client.get("/api/v1/predictions/recurring?user_id=demo-user")
        assert response.status_code == 200
        data = response.json()
        assert "recurring_payments" in data
