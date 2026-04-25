"""
Transaction Classifier
ML model for categorizing financial transactions into 18 categories
using TF-IDF text features and a Random Forest classifier.
"""

import os
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from scipy.sparse import hstack, csr_matrix

from app.utils.logger import ml_logger

logger = ml_logger


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Category Definitions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CATEGORIES = [
    "GROCERIES", "DINING", "TRANSPORTATION", "UTILITIES",
    "ENTERTAINMENT", "SHOPPING", "HEALTHCARE", "HOUSING",
    "TRANSFER", "SALARY", "INVESTMENT", "SUBSCRIPTION",
    "INSURANCE", "EDUCATION", "TRAVEL", "ATM_WITHDRAWAL",
    "FEES", "OTHER",
]

# Keyword-based rules — comprehensive Indian + global coverage
KEYWORD_RULES = {
    "ATM_WITHDRAWAL": ["atm", "cash withdrawal", "withdraw", "self-switch", "nfs", "cashnt",
                        "cash wdl"],
    "DINING": ["restaurant", "cafe", "coffee", "starbucks", "mcdonald", "pizza", "burger king",
               "subway", "kfc", "dominos", "food", "swiggy", "zomato", "doordash", "grubhub",
               "uber eats", "eatclub", "ccd", "chai", "bar", "pub", "brewery", "dining",
               "hotel", "ananda vilas"],
    "TRANSPORTATION": ["uber ride", "ola ride", "rapido", "petrol", "fuel", "shell", "bpcl",
                        "hpcl", "iocl", "toll", "fastag", "metro", "irctc", "railway",
                        "bus ticket", "indigo", "air india", "spicejet", "vistara",
                        "parking", "taxi", "train ticket", "fuel pu"],
    "UTILITIES": ["electricity", "electric", "water bill", "gas bill", "internet",
                   "phone bill", "broadband", "mobile recharge", "utility", "airtel",
                   "jio", "vodafone", "vi ", "bsnl", "act fibernet", "hathway",
                   "prepaid", "postpaid", "dth", "tatasky", "billdesk", "bescom",
                   "bwssb", "tneb", "recharge"],
    "ENTERTAINMENT": ["movie", "cinema", "theatre", "gaming", "spotify", "apple music",
                       "concert", "event", "ticket", "netflix", "prime video", "hotstar",
                       "bookmyshow", "pvr", "inox", "youtube premium", "steam",
                       "playstation", "xbox"],
    "SHOPPING": ["amazon", "flipkart", "ebay", "shop", "store", "mall", "purchase",
                  "myntra", "ajio", "nykaa", "reliance", "dmart", "bigbasket",
                  "blinkit", "zepto", "instamart", "tata neu", "croma", "ikea",
                  "decathlon", "lifestyle", "trends", "pantaloons", "thangamaligai",
                  "life style", "jewel"],
    "GROCERIES": ["grocery", "supermarket", "whole foods", "trader joe", "walmart",
                   "kroger", "safeway", "costco", "big bazaar", "dmart", "more",
                   "reliance fresh", "spencer", "nature basket", "organic"],
    "HEALTHCARE": ["hospital", "pharmacy", "medical", "doctor", "clinic", "health",
                    "dental", "apollo", "medplus", "medicine", "pharmeasy", "1mg",
                    "practo", "diagnostics", "lab", "pathology"],
    "HOUSING": ["rent", "mortgage", "property", "maintenance", "society", "hoa",
                "flat", "apartment", "house tax"],
    "TRANSFER": ["transfer", "p2a", "p2p", "razorpay", "paytm", "wallet",
                  "gpay", "phonepe", "cred", "bharatpe", "add-money", "add money",
                  "dummy name"],
    "SALARY": ["salary", "payroll", "wages", "income", "stipend", "oasys",
               "credit of interest", "interest credit"],
    "INVESTMENT": ["invest", "mutual fund", "stock", "shares", "sip", "trading",
                    "dividend", "bond", "etf", "zerodha", "groww", "upstox",
                    "indmoney", "coin", "nse", "bse", "demat"],
    "SUBSCRIPTION": ["subscription", "membership", "renewal", "monthly",
                      "hulu", "disney", "hbo"],
    "INSURANCE": ["insurance", "premium", "policy", "life insurance", "health insurance",
                   "lic", "acko", "digit", "hdfc ergo", "max life", "sbi life",
                   "bajaj allianz"],
    "EDUCATION": ["tuition", "course", "school", "college", "university", "udemy",
                   "coursera", "education", "book", "coaching", "exam", "test"],
    "TRAVEL": ["flight", "airline", "hotel", "booking", "airbnb", "travel",
                "makemytrip", "trip", "vacation", "goibibo", "yatra", "cleartrip",
                "ixigo", "oyo", "taj"],
    "FEES": ["fee", "charge", "penalty", "commission", "service charge",
             "cgst", "sgst", "gst", "tax", "usage charges", "imps p2a charges",
             "non scb", "atm usage"],
    "OTHER": [],
}


class TransactionClassifier:
    """
    Classifies financial transactions into categories using a hybrid approach:
    1. Keyword-based rules for high-confidence matches (priority)
    2. TF-IDF + Random Forest ML model for learned patterns (fallback)

    Keyword rules are prioritized because they are deterministic and
    accurate for Indian bank statement descriptions.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.vectorizer = TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.model_path = model_path

        # Try to load pre-trained model
        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def train(self, descriptions: List[str], amounts: List[float],
              labels: List[str]) -> dict:
        """
        Train the classifier on labeled transaction data.
        """
        logger.info(f"Training classifier on {len(descriptions)} samples")

        encoded_labels = self.label_encoder.fit_transform(labels)
        tfidf_matrix = self.vectorizer.fit_transform(descriptions)

        amounts_arr = np.array(amounts).reshape(-1, 1)
        log_amounts = np.log1p(np.abs(amounts_arr))
        numerical = csr_matrix(np.hstack([amounts_arr, log_amounts]))

        X = hstack([tfidf_matrix, numerical])

        self.model.fit(X, encoded_labels)
        self.is_trained = True

        cv_scores = cross_val_score(self.model, X, encoded_labels, cv=5, scoring="accuracy")

        metrics = {
            "accuracy_mean": round(float(cv_scores.mean()), 4),
            "accuracy_std": round(float(cv_scores.std()), 4),
            "n_samples": len(descriptions),
            "n_categories": len(self.label_encoder.classes_),
            "categories": list(self.label_encoder.classes_),
        }

        logger.info(f"Training complete - CV accuracy: {metrics['accuracy_mean']:.2%}")
        return metrics

    def predict(self, descriptions: List[str],
                amounts: Optional[List[float]] = None) -> List[str]:
        """
        Predict categories for transactions.
        Priority: keyword rules first, ML model as fallback.
        """
        results = []
        for i, desc in enumerate(descriptions):
            amount = amounts[i] if amounts else 0.0

            # Try keyword rules first (high confidence for known patterns)
            category = self._predict_keyword(desc)
            if category != "OTHER":
                results.append(category)
                continue

            # Fallback to ML model
            if self.is_trained:
                category = self._predict_ml(desc, amount)
                results.append(category)
            else:
                results.append("OTHER")

        return results

    def predict_with_confidence(self, descriptions: List[str],
                                  amounts: Optional[List[float]] = None) -> List[Tuple[str, float]]:
        """Predict categories with confidence scores."""
        results = []
        for i, desc in enumerate(descriptions):
            amount = amounts[i] if amounts else 0.0

            # Try keyword rules first (high confidence)
            category = self._predict_keyword(desc)
            if category != "OTHER":
                results.append((category, 0.95))
                continue

            # Fallback to ML
            if self.is_trained:
                category, confidence = self._predict_ml_with_confidence(desc, amount)
            else:
                confidence = 0.3
            results.append((category, confidence))

        return results

    def _predict_ml(self, description: str, amount: float) -> str:
        """ML-based prediction for a single transaction."""
        tfidf = self.vectorizer.transform([description])
        numerical = csr_matrix(np.array([[amount, np.log1p(abs(amount))]]))
        X = hstack([tfidf, numerical])

        pred = self.model.predict(X)[0]
        return self.label_encoder.inverse_transform([pred])[0]

    def _predict_ml_with_confidence(self, description: str,
                                      amount: float) -> Tuple[str, float]:
        """ML prediction with probability confidence."""
        tfidf = self.vectorizer.transform([description])
        numerical = csr_matrix(np.array([[amount, np.log1p(abs(amount))]]))
        X = hstack([tfidf, numerical])

        proba = self.model.predict_proba(X)[0]
        pred_idx = np.argmax(proba)
        confidence = float(proba[pred_idx])
        category = self.label_encoder.inverse_transform([pred_idx])[0]

        return category, confidence

    def _predict_keyword(self, description: str) -> str:
        """
        Rule-based prediction using keyword matching.
        Uses best-match scoring: picks the category with the longest keyword match,
        so more specific keywords win over generic ones.
        """
        desc_lower = description.lower()
        best_category = "OTHER"
        best_score = 0

        for category, keywords in KEYWORD_RULES.items():
            for kw in keywords:
                if kw in desc_lower:
                    # Score by keyword length (longer = more specific = better)
                    score = len(kw)
                    if score > best_score:
                        best_score = score
                        best_category = category

        return best_category

    def get_feature_importance(self, top_n: int = 20) -> List[dict]:
        """Return the most important features for classification."""
        if not self.is_trained:
            return []

        feature_names = self.vectorizer.get_feature_names_out().tolist()
        feature_names.extend(["amount", "log_amount"])

        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        return [
            {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
            for i in indices
        ]

    def save(self, path: str):
        """Save trained model to disk."""
        model_data = {
            "vectorizer": self.vectorizer,
            "model": self.model,
            "label_encoder": self.label_encoder,
            "is_trained": self.is_trained,
        }
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        """Load trained model from disk."""
        try:
            model_data = joblib.load(path)
            self.vectorizer = model_data["vectorizer"]
            self.model = model_data["model"]
            self.label_encoder = model_data["label_encoder"]
            self.is_trained = model_data["is_trained"]
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.warning(f"Could not load model from {path}: {e}")
            self.is_trained = False
