"""
Input validation utilities for files, amounts, and dates.
"""

import os
from typing import Optional

ALLOWED_EXTENSIONS = {".pdf", ".csv", ".xlsx", ".xls", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def validate_file_type(filename: str) -> bool:
    """Check if the file extension is supported."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def get_file_type(filename: str) -> Optional[str]:
    """Map file extension to internal type enum."""
    ext = os.path.splitext(filename)[1].lower()
    mapping = {
        ".pdf": "pdf",
        ".csv": "csv",
        ".xlsx": "excel",
        ".xls": "excel",
        ".png": "image",
        ".jpg": "image",
        ".jpeg": "image",
        ".tiff": "image",
        ".bmp": "image",
    }
    return mapping.get(ext)


def validate_file_size(file_size: int) -> bool:
    """Check if file size is within limit."""
    return 0 < file_size <= MAX_FILE_SIZE


def validate_amount(amount_str: str) -> Optional[float]:
    """
    Parse and validate a monetary amount string.
    Handles formats: 1,234.56 | 1.234,56 | $1234.56 | -1234.56
    """
    if not amount_str:
        return None
    try:
        cleaned = amount_str.strip()
        # Remove currency symbols
        for sym in ["$", "€", "£", "₹", "¥", "Rs", "INR", "USD"]:
            cleaned = cleaned.replace(sym, "")
        cleaned = cleaned.strip()

        # Handle parentheses for negative
        if cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = "-" + cleaned[1:-1]

        # Detect comma as decimal separator (European)
        if "," in cleaned and "." in cleaned:
            if cleaned.rindex(",") > cleaned.rindex("."):
                cleaned = cleaned.replace(".", "").replace(",", ".")
            else:
                cleaned = cleaned.replace(",", "")
        elif "," in cleaned:
            parts = cleaned.split(",")
            if len(parts[-1]) == 2:  # likely decimal comma
                cleaned = cleaned.replace(",", ".")
            else:
                cleaned = cleaned.replace(",", "")

        return round(float(cleaned), 2)
    except (ValueError, IndexError):
        return None


def validate_category(category: str) -> bool:
    """Check if category is in the allowed list."""
    valid_categories = {
        "GROCERIES", "DINING", "TRANSPORTATION", "UTILITIES",
        "ENTERTAINMENT", "SHOPPING", "HEALTHCARE", "HOUSING",
        "TRANSFER", "SALARY", "INVESTMENT", "SUBSCRIPTION",
        "INSURANCE", "EDUCATION", "TRAVEL", "ATM_WITHDRAWAL",
        "FEES", "OTHER",
    }
    return category.upper() in valid_categories
