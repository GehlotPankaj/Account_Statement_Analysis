"""
Service-layer tests — unit tests for document processing, parsing, and business services.
"""

import os
import sys
import pytest
import tempfile
import csv
from datetime import date, datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Validators
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestValidators:
    """Test validation utilities."""

    def test_validate_file_type_valid(self):
        from app.utils.validators import validate_file_type
        assert validate_file_type("statement.pdf") is True
        assert validate_file_type("data.csv") is True
        assert validate_file_type("report.xlsx") is True
        assert validate_file_type("scan.png") is True

    def test_validate_file_type_invalid(self):
        from app.utils.validators import validate_file_type
        assert validate_file_type("virus.exe") is False
        assert validate_file_type("script.py") is False
        assert validate_file_type("archive.zip") is False

    def test_validate_amount(self):
        from app.utils.validators import validate_amount
        assert validate_amount("1,234.56") == 1234.56
        assert validate_amount("$500.00") == 500.00
        assert validate_amount("-100.50") == -100.50
        assert validate_amount("1000") == 1000.0

    def test_validate_amount_invalid(self):
        from app.utils.validators import validate_amount
        assert validate_amount("not a number") is None
        assert validate_amount("") is None

    def test_validate_category(self):
        from app.utils.validators import validate_category
        assert validate_category("GROCERIES") is True
        assert validate_category("DINING") is True
        assert validate_category("INVALID_CATEGORY") is False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestHelpers:
    """Test helper utilities."""

    def test_safe_filename(self):
        from app.utils.helpers import safe_filename
        result = safe_filename("My Statement (2024).pdf")
        assert ".pdf" in result
        assert " " not in result

    def test_parse_date(self):
        from app.utils.helpers import parse_date
        d = parse_date("01/15/2024")
        assert d is not None
        assert d.year == 2024
        assert d.month == 1

    def test_format_currency(self):
        from app.utils.helpers import format_currency
        assert format_currency(1234.56) == "$1,234.56"
        assert format_currency(0) == "$0.00"

    def test_calculate_percentage(self):
        from app.utils.helpers import calculate_percentage
        assert calculate_percentage(25, 100) == 25.0
        assert calculate_percentage(0, 0) == 0.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Text Extractor
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestTextExtractor:
    """Test text extraction and cleaning."""

    def test_clean_text(self):
        from app.services.text_extractor import TextExtractor
        extractor = TextExtractor()
        result = extractor.clean_text("  Hello   World  \n\n\n  Test  ")
        assert "Hello" in result
        assert "World" in result

    def test_extract_key_value_pairs(self):
        from app.services.text_extractor import TextExtractor
        extractor = TextExtractor()
        text = "Account Number: 123456789\nBalance: $1,500.00\nDate: 01/15/2024"
        pairs = extractor.extract_key_value_pairs(text)
        assert len(pairs) > 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Transaction Parser
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestTransactionParser:
    """Test transaction parsing."""

    def test_parse_csv_dataframe(self):
        import pandas as pd
        from app.services.transaction_parser import TransactionParser

        parser = TransactionParser()
        df = pd.DataFrame({
            "Date": ["01/15/2024", "01/16/2024"],
            "Description": ["AMAZON", "STARBUCKS"],
            "Debit": [45.67, 5.50],
            "Credit": [None, None],
            "Balance": [954.33, 948.83],
        })

        transactions = parser.parse_dataframe(df)
        assert len(transactions) >= 2
        assert transactions[0]["description"] == "AMAZON"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Document Processor
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDocumentProcessor:
    """Test file processing pipeline."""

    def test_process_csv_file(self):
        from app.services.document_processor import DocumentProcessor

        processor = DocumentProcessor()

        # Create temp CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False,
                                          newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Date", "Description", "Debit", "Credit", "Balance"])
            writer.writerow(["01/15/2024", "AMAZON", "45.67", "", "954.33"])
            writer.writerow(["01/16/2024", "STARBUCKS", "5.50", "", "948.83"])
            temp_path = f.name

        try:
            result = processor.process_file(temp_path)
            assert result is not None
            assert result["file_type"] == "csv"
            assert result["dataframe"] is not None
            assert len(result["dataframe"]) == 2
        finally:
            os.unlink(temp_path)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pattern Analyzer
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestPatternAnalyzer:
    """Test pattern analysis."""

    def test_analyze_spending(self):
        from app.services.pattern_analyzer import PatternAnalyzer

        analyzer = PatternAnalyzer()
        transactions = [
            {"transaction_date": "2024-01-15", "description": "AMAZON",
             "amount": 45.67, "transaction_type": "debit", "category": "SHOPPING"},
            {"transaction_date": "2024-01-16", "description": "STARBUCKS",
             "amount": 5.50, "transaction_type": "debit", "category": "DINING"},
            {"transaction_date": "2024-01-17", "description": "SALARY",
             "amount": 5000, "transaction_type": "credit", "category": "SALARY"},
        ]

        result = analyzer.analyze_spending(transactions)
        assert result["total_spent"] == 51.17
        assert result["total_income"] == 5000.0
        assert result["net_savings"] > 0
        assert len(result["breakdown"]) == 2

    def test_analyze_empty(self):
        from app.services.pattern_analyzer import PatternAnalyzer
        analyzer = PatternAnalyzer()
        result = analyzer.analyze_spending([])
        assert result["total_spent"] == 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Classifier Service
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestClassifierService:
    """Test classification service."""

    def test_classify_single(self):
        from app.services.classifier import ClassifierService
        service = ClassifierService()
        result = service.classify_single("STARBUCKS COFFEE #123", 5.50)
        assert "category" in result
        assert result["category"]  # Should have a non-empty category
        assert "confidence_score" in result
