"""
Classifier Service — wraps ML classifier for the API layer.
"""

from typing import List, Tuple
from app.ml.inference.model_server import model_server
from app.utils.logger import app_logger

logger = app_logger


class ClassifierService:
    """Service layer for transaction classification."""

    def classify_transactions(self, transactions: List[dict]) -> List[dict]:
        """
        Classify a list of transactions, adding category and confidence_score.
        """
        classifier = model_server.classifier
        merchant_id = model_server.merchant_identifier

        descriptions = [t.get("description", "") for t in transactions]
        amounts = [float(t.get("amount", 0)) for t in transactions]

        # Get predictions with confidence
        predictions = classifier.predict_with_confidence(descriptions, amounts)

        results = []
        for i, txn in enumerate(transactions):
            category, confidence = predictions[i]
            merchant_info = merchant_id.extract_merchant_info(txn.get("description", ""))

            # Use merchant-derived category if confidence is higher
            if merchant_info["category"] and merchant_info["confidence"] > confidence:
                category = merchant_info["category"]
                confidence = merchant_info["confidence"]
            
            # Force credit type for income categories
            txn_type = txn.get("transaction_type", "debit")
            if category in ["SALARY", "INCOME", "INTEREST", "REFUND", "DIVIDEND"]:
                txn_type = "credit"
            
            # Investment returns are also credits
            if category == "INVESTMENT" and txn.get("description", "").lower().find("credit") != -1:
                txn_type = "credit"

            results.append({
                **txn,
                "category": category,
                "confidence_score": round(confidence, 4),
                "merchant_name": merchant_info["name"],
                "transaction_type": txn_type,
            })

        logger.info(f"Classified {len(results)} transactions")
        return results

    def classify_single(self, description: str, amount: float) -> dict:
        """Classify a single transaction."""
        result = self.classify_transactions([{
            "description": description,
            "amount": amount,
        }])
        return result[0] if result else {}
