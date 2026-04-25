"""
General helper utilities — UUID generation, pagination, date helpers.
"""

import uuid
import os
from datetime import datetime, date
from typing import Optional


def generate_uuid() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist, return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def safe_filename(filename: str) -> str:
    """Generate a safe, unique filename preserving the extension."""
    name, ext = os.path.splitext(filename)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return f"{safe}_{generate_uuid()[:8]}{ext}"


def paginate(total: int, skip: int = 0, limit: int = 100) -> dict:
    """Generate pagination metadata."""
    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "has_more": (skip + limit) < total,
        "page": (skip // limit) + 1 if limit > 0 else 1,
        "total_pages": (total + limit - 1) // limit if limit > 0 else 1,
    }


def parse_date_flexible(date_str: str) -> Optional[date]:
    """
    Parse dates in multiple common formats.
    Returns None if no format matches.
    """
    formats = [
        "%Y-%m-%d",       # 2024-01-15
        "%m/%d/%Y",       # 01/15/2024
        "%d/%m/%Y",       # 15/01/2024
        "%m-%d-%Y",       # 01-15-2024
        "%d-%m-%Y",       # 15-01-2024
        "%d %b %Y",       # 15 Jan 2024
        "%d %b %y",       # 04 Jul 19 (Indian bank 2-digit year)
        "%d %B %Y",       # 15 January 2024
        "%b %d, %Y",      # Jan 15, 2024
        "%B %d, %Y",      # January 15, 2024
        "%Y/%m/%d",       # 2024/01/15
        "%d.%m.%Y",       # 15.01.2024
        "%d-%b-%Y",       # 15-Jan-2024
        "%d-%b-%y",       # 15-Jan-19
    ]
    cleaned = date_str.strip()
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def format_currency(amount: float, symbol: str = "Rs.") -> str:
    """Format amount as currency string (INR by default)."""
    if amount < 0:
        return f"-{symbol}{abs(amount):,.2f}"
    return f"{symbol}{amount:,.2f}"


def calculate_percentage(part: float, whole: float) -> float:
    """Calculate percentage, returning 0 if whole is zero."""
    if whole == 0:
        return 0.0
    return round((part / whole) * 100, 2)
