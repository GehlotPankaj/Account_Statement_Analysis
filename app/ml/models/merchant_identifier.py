"""
Merchant Identifier
Normalizes and identifies merchant names from raw transaction descriptions
using fuzzy matching and a curated merchant database.
"""

import re
from typing import Optional, Dict, List
from difflib import SequenceMatcher

from app.utils.logger import ml_logger

logger = ml_logger


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Curated Merchant Database
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MERCHANT_DB = {
    # Shopping
    "amazon": {"name": "Amazon", "category": "SHOPPING", "type": "online_retail"},
    "flipkart": {"name": "Flipkart", "category": "SHOPPING", "type": "online_retail"},
    "walmart": {"name": "Walmart", "category": "GROCERIES", "type": "retail"},
    "target": {"name": "Target", "category": "SHOPPING", "type": "retail"},
    "costco": {"name": "Costco", "category": "GROCERIES", "type": "wholesale"},
    "myntra": {"name": "Myntra", "category": "SHOPPING", "type": "online_retail"},
    "ajio": {"name": "AJIO", "category": "SHOPPING", "type": "online_retail"},
    "nykaa": {"name": "Nykaa", "category": "SHOPPING", "type": "online_retail"},
    "croma": {"name": "Croma", "category": "SHOPPING", "type": "electronics"},
    "lifestyle": {"name": "Lifestyle", "category": "SHOPPING", "type": "retail"},
    "thangamaligai": {"name": "G R Thangamaligai", "category": "SHOPPING", "type": "jewellery"},
    "life style": {"name": "Lifestyle", "category": "SHOPPING", "type": "retail"},

    # Dining / Food
    "starbucks": {"name": "Starbucks", "category": "DINING", "type": "cafe"},
    "mcdonald": {"name": "McDonald's", "category": "DINING", "type": "fast_food"},
    "subway": {"name": "Subway", "category": "DINING", "type": "fast_food"},
    "domino": {"name": "Domino's Pizza", "category": "DINING", "type": "restaurant"},
    "swiggy": {"name": "Swiggy", "category": "DINING", "type": "food_delivery"},
    "zomato": {"name": "Zomato", "category": "DINING", "type": "food_delivery"},
    "uber eats": {"name": "Uber Eats", "category": "DINING", "type": "food_delivery"},

    # Transportation
    "uber": {"name": "Uber", "category": "TRANSPORTATION", "type": "ride_hailing"},
    "lyft": {"name": "Lyft", "category": "TRANSPORTATION", "type": "ride_hailing"},
    "ola": {"name": "Ola", "category": "TRANSPORTATION", "type": "ride_hailing"},
    "rapido": {"name": "Rapido", "category": "TRANSPORTATION", "type": "ride_hailing"},
    "shell": {"name": "Shell", "category": "TRANSPORTATION", "type": "fuel"},
    "bp": {"name": "BP", "category": "TRANSPORTATION", "type": "fuel"},
    "irctc": {"name": "IRCTC", "category": "TRAVEL", "type": "railway"},

    # Subscriptions / Entertainment
    "netflix": {"name": "Netflix", "category": "ENTERTAINMENT", "type": "streaming"},
    "spotify": {"name": "Spotify", "category": "ENTERTAINMENT", "type": "streaming"},
    "apple": {"name": "Apple", "category": "SUBSCRIPTION", "type": "tech"},
    "google": {"name": "Google", "category": "SUBSCRIPTION", "type": "tech"},
    "microsoft": {"name": "Microsoft", "category": "SUBSCRIPTION", "type": "tech"},
    "adobe": {"name": "Adobe", "category": "SUBSCRIPTION", "type": "software"},
    "amazon prime": {"name": "Amazon Prime", "category": "SUBSCRIPTION", "type": "membership"},
    "disney": {"name": "Disney+", "category": "ENTERTAINMENT", "type": "streaming"},
    "hotstar": {"name": "Disney+ Hotstar", "category": "ENTERTAINMENT", "type": "streaming"},
    "bookmyshow": {"name": "BookMyShow", "category": "ENTERTAINMENT", "type": "ticketing"},

    # Groceries
    "whole foods": {"name": "Whole Foods", "category": "GROCERIES", "type": "grocery"},
    "trader joe": {"name": "Trader Joe's", "category": "GROCERIES", "type": "grocery"},
    "kroger": {"name": "Kroger", "category": "GROCERIES", "type": "grocery"},
    "big bazaar": {"name": "Big Bazaar", "category": "GROCERIES", "type": "grocery"},
    "dmart": {"name": "D-Mart", "category": "GROCERIES", "type": "grocery"},
    "bigbasket": {"name": "BigBasket", "category": "GROCERIES", "type": "grocery"},
    "blinkit": {"name": "Blinkit", "category": "GROCERIES", "type": "grocery"},
    "zepto": {"name": "Zepto", "category": "GROCERIES", "type": "grocery"},

    # Utilities / Telecom
    "airtel": {"name": "Airtel", "category": "UTILITIES", "type": "telecom"},
    "jio": {"name": "Jio", "category": "UTILITIES", "type": "telecom"},
    "vodafone": {"name": "Vodafone", "category": "UTILITIES", "type": "telecom"},
    "bsnl": {"name": "BSNL", "category": "UTILITIES", "type": "telecom"},
    "billdesk": {"name": "BillDesk", "category": "UTILITIES", "type": "bill_payment"},

    # Payments / Wallets
    "paytm": {"name": "Paytm", "category": "TRANSFER", "type": "wallet"},
    "phonepe": {"name": "PhonePe", "category": "TRANSFER", "type": "upi"},
    "gpay": {"name": "Google Pay", "category": "TRANSFER", "type": "upi"},
    "cred": {"name": "CRED", "category": "TRANSFER", "type": "payment"},

    # Investment
    "zerodha": {"name": "Zerodha", "category": "INVESTMENT", "type": "brokerage"},
    "groww": {"name": "Groww", "category": "INVESTMENT", "type": "brokerage"},
    "upstox": {"name": "Upstox", "category": "INVESTMENT", "type": "brokerage"},

    # Insurance
    "lic": {"name": "LIC", "category": "INSURANCE", "type": "life_insurance"},

    # Healthcare
    "apollo": {"name": "Apollo", "category": "HEALTHCARE", "type": "hospital"},
    "pharmeasy": {"name": "PharmEasy", "category": "HEALTHCARE", "type": "pharmacy"},
}


class MerchantIdentifier:
    """
    Identifies and normalizes merchant names from raw transaction descriptions.
    Uses exact matching, fuzzy matching, and pattern extraction.
    """

    def __init__(self):
        self.merchant_db = MERCHANT_DB
        self._noise_patterns = [
            r"\b\d{4,}\b",       # Long numbers (reference IDs)
            r"\b[A-Z]{2}\d+\b",  # Codes like AB1234
            r"\*+\d+",           # Masked card numbers
            r"#\d+",             # Order numbers
            r"\bPOS\b",          # POS terminal
            r"\bDEBIT\b",
            r"\bCREDIT\b",
            r"\bCARD\b",
            r"\bTXN\b",
            r"\bREF\b",
        ]

    def normalize_merchant_name(self, description: str) -> str:
        """
        Clean and normalize a merchant name from a transaction description.

        1. Remove noise (reference numbers, codes)
        2. Try exact DB match
        3. Try fuzzy matching
        4. Return cleaned version
        """
        cleaned = self._clean_description(description)

        # Exact match
        exact = self._exact_match(cleaned)
        if exact:
            return exact

        # Fuzzy match
        fuzzy = self._fuzzy_match(cleaned)
        if fuzzy:
            return fuzzy

        # Return cleaned version with title case
        return self._title_case(cleaned)

    def extract_merchant_info(self, description: str) -> dict:
        """
        Extract full merchant information from description.

        Returns:
            dict with name, category, type, confidence
        """
        cleaned = self._clean_description(description)

        # Try exact match
        for key, info in self.merchant_db.items():
            if key in cleaned.lower():
                return {
                    "name": info["name"],
                    "category": info["category"],
                    "type": info["type"],
                    "confidence": 0.95,
                }

        # Try fuzzy match
        best_match, best_score = None, 0
        for key, info in self.merchant_db.items():
            score = SequenceMatcher(None, cleaned.lower(), key).ratio()
            if score > best_score and score > 0.6:
                best_score = score
                best_match = info

        if best_match:
            return {
                "name": best_match["name"],
                "category": best_match["category"],
                "type": best_match["type"],
                "confidence": round(best_score, 2),
            }

        return {
            "name": self._title_case(cleaned),
            "category": None,
            "type": "unknown",
            "confidence": 0.0,
        }

    def _clean_description(self, description: str) -> str:
        """Remove noise from description."""
        text = description.strip()
        for pattern in self._noise_patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _exact_match(self, cleaned: str) -> Optional[str]:
        """Try exact substring match against merchant DB."""
        lower = cleaned.lower()
        for key, info in self.merchant_db.items():
            if key in lower:
                return info["name"]
        return None

    def _fuzzy_match(self, cleaned: str, threshold: float = 0.7) -> Optional[str]:
        """Fuzzy match against merchant DB."""
        lower = cleaned.lower()
        best_name, best_score = None, 0

        for key, info in self.merchant_db.items():
            score = SequenceMatcher(None, lower, key).ratio()
            if score > best_score and score >= threshold:
                best_score = score
                best_name = info["name"]

        return best_name

    def _title_case(self, text: str) -> str:
        """Smart title case, preserving short words."""
        words = text.split()
        if not words:
            return text
        result = [words[0].capitalize()]
        for w in words[1:]:
            if len(w) <= 2:
                result.append(w.upper())
            else:
                result.append(w.capitalize())
        return " ".join(result)

    def batch_identify(self, descriptions: List[str]) -> List[dict]:
        """Identify merchants for a batch of descriptions."""
        return [self.extract_merchant_info(desc) for desc in descriptions]
