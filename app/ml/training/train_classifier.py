"""
Training pipeline for the Transaction Classifier.
Generates synthetic labeled data and trains the TF-IDF + RandomForest model.
"""

import os
import sys
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.ml.models.transaction_classifier import TransactionClassifier, KEYWORD_RULES
from app.utils.logger import ml_logger

logger = ml_logger


def generate_training_data(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generate synthetic labeled transaction data for training.
    Uses realistic description templates for each category.
    """
    templates = {
        "GROCERIES": [
            "WHOLE FOODS MARKET #{}", "TRADER JOE'S #{}", "WALMART SUPERCENTER",
            "KROGER #{}", "SAFEWAY #{}", "COSTCO WHOLESALE", "TARGET GROCERY",
            "ALDI STORE #{}", "Big Bazaar {}", "DMart Retail {}",
            "Fresh Farms Market", "LOCAL GROCERY STORE",
        ],
        "DINING": [
            "STARBUCKS COFFEE #{}", "MCDONALD'S #{}", "CHIPOTLE MEXICAN GRILL",
            "DOMINO'S PIZZA #{}", "SUBWAY #{}", "Swiggy ORDER#{}", "Zomato ORDER#{}",
            "UBER EATS *{}", "DoorDash *{}", "LOCAL RESTAURANT",
            "PIZZA HUT #{}", "KFC #{}",
        ],
        "TRANSPORTATION": [
            "UBER TRIP {}", "LYFT RIDE {}", "OLA RIDE {}", "SHELL OIL #{}",
            "BP SERVICE STATION", "METRO CARD RELOAD", "PARKING METER",
            "TOLL PLAZA {}", "AUTO FARE", "TAXI RIDE {}",
        ],
        "UTILITIES": [
            "ELECTRIC BILL PAYMENT", "CITY WATER SERVICES", "GAS COMPANY BILL",
            "INTERNET SERVICE PROVIDER", "PHONE BILL PAYMENT",
            "BROADBAND MONTHLY", "MOBILE RECHARGE", "UTILITY PAYMENT",
        ],
        "ENTERTAINMENT": [
            "AMC THEATRES #{}", "MOVIE TICKET {}", "GAMING PURCHASE",
            "CONCERT TICKET {}", "SPOTIFY PREMIUM", "APPLE MUSIC",
            "STEAM GAMES", "EVENT TICKETS {}",
        ],
        "SHOPPING": [
            "AMAZON.COM *{}", "FLIPKART *{}", "EBAY PURCHASE",
            "BEST BUY #{}", "ZARA #{}", "H&M #{}", "IKEA #{}",
            "MYNTRA ORDER#{}", "ONLINE PURCHASE #{}", "RETAIL STORE #{}",
        ],
        "HEALTHCARE": [
            "APOLLO HOSPITAL", "CVS PHARMACY #{}", "WALGREENS #{}",
            "DOCTOR CONSULTATION", "MEDICAL LAB TESTS", "DENTAL CLINIC",
            "MEDPLUS PHARMACY", "HOSPITAL BILL", "HEALTH CHECKUP",
        ],
        "HOUSING": [
            "RENT PAYMENT", "MORTGAGE PAYMENT", "PROPERTY TAX",
            "HOME MAINTENANCE", "SOCIETY MAINTENANCE FEE",
            "HOA DUES", "REPAIR AND MAINTENANCE",
        ],
        "TRANSFER": [
            "NEFT TO {} *{}", "IMPS TRANSFER {}", "UPI/{}",
            "WIRE TRANSFER {}", "ZELLE PAYMENT TO {}", "PAYPAL TRANSFER",
            "GPAY TRANSFER {}", "PHONEPE TO {}", "VENMO PAYMENT",
        ],
        "SALARY": [
            "SALARY CREDIT {}", "PAYROLL {}", "WAGES DEPOSIT",
            "MONTHLY SALARY", "INCOME CREDIT", "STIPEND PAYMENT",
        ],
        "INVESTMENT": [
            "MUTUAL FUND SIP {}", "STOCK PURCHASE {}", "ETF INVESTMENT",
            "ZERODHA TRADING", "GROWW SIP", "INVESTMENT DEPOSIT",
            "BOND PURCHASE", "DIVIDEND CREDIT",
        ],
        "SUBSCRIPTION": [
            "NETFLIX MONTHLY", "AMAZON PRIME MEMBERSHIP", "DISNEY+ SUBSCRIPTION",
            "HBO MAX", "LINKEDIN PREMIUM", "GITHUB SUBSCRIPTION",
            "CLOUD STORAGE MONTHLY", "MEDIUM MEMBERSHIP",
        ],
        "INSURANCE": [
            "LIFE INSURANCE PREMIUM", "HEALTH INSURANCE PAYMENT",
            "AUTO INSURANCE RENEWAL", "HOME INSURANCE PREMIUM",
            "INSURANCE POLICY {} PAYMENT",
        ],
        "EDUCATION": [
            "UNIVERSITY TUITION FEE", "UDEMY COURSE", "COURSERA PAYMENT",
            "SCHOOL FEE PAYMENT", "BOOK PURCHASE", "EDUCATION LOAN EMI",
            "COLLEGE FEE {}", "ONLINE COURSE {}",
        ],
        "TRAVEL": [
            "FLIGHT BOOKING {}", "HOTEL RESERVATION {}", "AIRBNB #{}",
            "MAKEMYTRIP BOOKING", "AIRLINE TICKET {}", "TRAVEL PACKAGE",
            "BOOKING.COM HOTEL", "VACATION RENTAL",
        ],
        "ATM_WITHDRAWAL": [
            "ATM CASH WITHDRAWAL", "ATM WDL #{}", "CASH WITHDRAWAL ATM",
            "ATM #{} WITHDRAWAL", "SELF ATM WITHDRAWAL",
        ],
        "FEES": [
            "MONTHLY SERVICE FEE", "ATM FEE", "OVERDRAFT FEE",
            "LATE PAYMENT PENALTY", "TRANSACTION FEE",
            "SERVICE CHARGE", "ANNUAL FEE", "INTEREST CHARGE",
        ],
        "OTHER": [
            "MISCELLANEOUS PAYMENT", "OTHER TRANSACTION", "UNKNOWN MERCHANT",
            "POS TRANSACTION #{}", "GENERAL PURCHASE", "DEBIT CARD TXN",
        ],
    }

    # Amount ranges per category
    amount_ranges = {
        "GROCERIES": (15, 300), "DINING": (5, 120), "TRANSPORTATION": (3, 80),
        "UTILITIES": (30, 250), "ENTERTAINMENT": (5, 100), "SHOPPING": (10, 500),
        "HEALTHCARE": (20, 1000), "HOUSING": (500, 3000), "TRANSFER": (50, 5000),
        "SALARY": (2000, 15000), "INVESTMENT": (100, 10000),
        "SUBSCRIPTION": (5, 50), "INSURANCE": (50, 500), "EDUCATION": (50, 5000),
        "TRAVEL": (100, 3000), "ATM_WITHDRAWAL": (20, 500), "FEES": (1, 50),
        "OTHER": (5, 200),
    }

    records = []
    for _ in range(n_samples):
        category = random.choice(list(templates.keys()))
        template = random.choice(templates[category])
        # Count placeholders and provide the right number of args
        placeholder_count = template.count("{}")
        if placeholder_count > 0:
            args = [random.randint(100, 99999) for _ in range(placeholder_count)]
            desc = template.format(*args)
        else:
            desc = template
        lo, hi = amount_ranges[category]
        amount = round(random.uniform(lo, hi), 2)
        txn_type = "credit" if category == "SALARY" else "debit"

        records.append({
            "description": desc,
            "amount": amount,
            "category": category,
            "transaction_type": txn_type,
        })

    return pd.DataFrame(records)


def train_classification_model():
    """Full training pipeline for the transaction classifier."""
    logger.info("=" * 60)
    logger.info("TRAINING TRANSACTION CLASSIFIER")
    logger.info("=" * 60)

    # Generate or load training data
    training_path = "data/training/labeled_transactions.csv"
    if os.path.exists(training_path):
        df = pd.read_csv(training_path)
        logger.info(f"Loaded {len(df)} labeled transactions from {training_path}")
    else:
        df = generate_training_data(5000)
        os.makedirs("data/training", exist_ok=True)
        df.to_csv(training_path, index=False)
        logger.info(f"Generated {len(df)} synthetic training samples")

    # Train model
    classifier = TransactionClassifier()
    metrics = classifier.train(
        descriptions=df["description"].tolist(),
        amounts=df["amount"].tolist(),
        labels=df["category"].tolist(),
    )

    logger.info(f"Training Metrics: {metrics}")

    # Save model
    model_dir = "app/static/models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "transaction_classifier.pkl")
    classifier.save(model_path)

    # Feature importance
    importance = classifier.get_feature_importance(top_n=10)
    logger.info("Top 10 Feature Importances:")
    for feat in importance:
        logger.info(f"  {feat['feature']}: {feat['importance']}")

    return metrics


if __name__ == "__main__":
    train_classification_model()
