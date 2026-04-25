"""
Seed Data Script
Generates synthetic training data, trains all ML models,
and optionally seeds the database with sample transactions.
"""

import os
import sys
import uuid
import random
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def seed_all():
    """Run full seed pipeline: data generation + model training."""
    print("=" * 60)
    print("  ACCOUNT STATEMENT ANALYSIS - SETUP")
    print("=" * 60)

    # Step 1: Setup database
    print("\n[1/4] Setting up database...")
    from app.database import engine, Base, SessionLocal
    from app.models import User, Statement, Transaction
    Base.metadata.create_all(bind=engine)
    print("  [OK] Database tables created")

    # Step 2: Train classifier
    print("\n[2/4] Training transaction classifier...")
    from app.ml.training.train_classifier import train_classification_model
    metrics = train_classification_model()
    print(f"  [OK] Classifier trained - accuracy: {metrics['accuracy_mean']:.2%}")

    # Step 3: Train anomaly detector
    print("\n[3/4] Training anomaly detector...")
    from app.ml.training.train_anomaly import train_anomaly_model
    train_anomaly_model()
    print("  [OK] Anomaly detector trained")

    # Step 4: Train predictor
    print("\n[4/4] Training spending predictor...")
    from app.ml.training.train_predictor import train_prediction_model
    train_prediction_model()
    print("  [OK] Spending predictor trained")

    # Create sample CSV for upload testing
    _create_sample_csv()

    print("\n" + "=" * 60)
    print("  ALL DONE!")
    print("  Run: uvicorn app.main:app --reload")
    print("  Open: http://localhost:8000")
    print("=" * 60)


def seed_sample_data():
    """Insert sample user, statement, and transactions into the database."""
    from app.database import SessionLocal
    from app.models import User, Statement, Transaction
    from app.ml.models.transaction_classifier import TransactionClassifier, KEYWORD_RULES

    db = SessionLocal()
    try:
        # Check if already seeded
        existing = db.query(User).filter(User.user_id == "demo-user").first()
        if existing:
            print("  -> Sample data already exists, skipping")
            return

        # Create demo user
        user = User(
            user_id="demo-user",
            email="demo@example.com",
            password_hash="demo-hash",
            full_name="Demo User",
        )
        db.add(user)

        # Create demo statement
        stmt = Statement(
            statement_id="demo-statement",
            user_id="demo-user",
            file_name="sample_statement.csv",
            file_path="data/sample/sample_statement.csv",
            file_type="csv",
            bank_name="Demo Bank",
            account_type="Savings",
            status="completed",
            total_transactions="100",
            processed_at=datetime.utcnow(),
        )
        db.add(stmt)

        # Generate sample transactions
        categories_templates = {
            "GROCERIES": ["Whole Foods Market", "Trader Joe's", "Walmart Grocery", "Kroger", "Big Bazaar"],
            "DINING": ["Starbucks Coffee", "McDonald's", "Domino's Pizza", "Swiggy Order", "Zomato"],
            "TRANSPORTATION": ["Uber Trip", "Ola Ride", "Shell Fuel Station", "Metro Card", "Parking Fee"],
            "UTILITIES": ["Electric Bill", "Water Bill", "Internet Service", "Phone Bill", "Gas Bill"],
            "ENTERTAINMENT": ["Netflix", "Spotify Premium", "Movie Ticket", "Concert Ticket", "Gaming"],
            "SHOPPING": ["Amazon.com", "Flipkart", "Best Buy", "Zara", "H&M"],
            "HEALTHCARE": ["Apollo Pharmacy", "Doctor Visit", "Lab Tests", "Medical Insurance", "Hospital"],
            "HOUSING": ["Monthly Rent", "Society Maintenance", "Home Repair", "Property Tax"],
            "TRANSFER": ["Bank Transfer", "UPI Payment", "NEFT Transfer", "PayPal"],
            "SALARY": ["Monthly Salary Credit"],
            "SUBSCRIPTION": ["Netflix Monthly", "Amazon Prime", "Microsoft 365", "Adobe CC"],
            "ATM_WITHDRAWAL": ["ATM Cash Withdrawal"],
            "FEES": ["Service Fee", "Annual Fee", "Transaction Charge"],
        }

        amount_ranges = {
            "GROCERIES": (20, 250), "DINING": (5, 80), "TRANSPORTATION": (5, 60),
            "UTILITIES": (30, 200), "ENTERTAINMENT": (8, 50), "SHOPPING": (15, 400),
            "HEALTHCARE": (25, 500), "HOUSING": (800, 2500), "TRANSFER": (50, 2000),
            "SALARY": (4000, 8000), "SUBSCRIPTION": (8, 30), "ATM_WITHDRAWAL": (50, 500),
            "FEES": (2, 30),
        }

        base_date = datetime(2024, 1, 1)
        balance = 15000.0

        for i in range(100):
            txn_date = base_date + timedelta(days=random.randint(0, 365))
            category = random.choice(list(categories_templates.keys()))
            description = random.choice(categories_templates[category])
            lo, hi = amount_ranges[category]
            amount = round(random.uniform(lo, hi), 2)

            txn_type = "credit" if category == "SALARY" else "debit"
            if txn_type == "credit":
                balance += amount
            else:
                balance -= amount

            txn = Transaction(
                transaction_id=str(uuid.uuid4()),
                statement_id="demo-statement",
                transaction_date=txn_date.date(),
                description=description,
                amount=amount,
                transaction_type=txn_type,
                balance=round(balance, 2),
                category=category,
                merchant_name=description,
                is_recurring=category in ["SUBSCRIPTION", "HOUSING", "UTILITIES", "SALARY"],
                is_anomaly=random.random() < 0.05,
                anomaly_score=round(random.uniform(0, 0.3), 4) if random.random() > 0.05 else round(random.uniform(0.6, 1.0), 4),
                confidence_score=round(random.uniform(0.7, 0.99), 4),
            )
            db.add(txn)

        db.commit()
        print(f"  -> Created demo user, 1 statement, 100 transactions")

    except Exception as e:
        db.rollback()
        print(f"  [FAIL] Error seeding data: {e}")
    finally:
        db.close()

    # Also create sample CSV file
    _create_sample_csv()


def _create_sample_csv():
    """Create a sample CSV file for upload testing."""
    import csv
    os.makedirs("data/sample", exist_ok=True)
    filepath = "data/sample/sample_statement.csv"

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Description", "Debit", "Credit", "Balance"])
        writer.writerow(["01/15/2024", "AMAZON.COM *AB1234", "45.67", "", "9954.33"])
        writer.writerow(["01/16/2024", "STARBUCKS COFFEE #123", "5.50", "", "9948.83"])
        writer.writerow(["01/17/2024", "SALARY CREDIT JAN", "", "5000.00", "14948.83"])
        writer.writerow(["01/18/2024", "UBER TRIP DOWNTOWN", "12.30", "", "14936.53"])
        writer.writerow(["01/20/2024", "NETFLIX MONTHLY", "15.99", "", "14920.54"])
        writer.writerow(["01/22/2024", "WHOLE FOODS MARKET", "87.45", "", "14833.09"])
        writer.writerow(["01/25/2024", "ELECTRIC BILL PAYMENT", "95.00", "", "14738.09"])
        writer.writerow(["01/27/2024", "ATM CASH WITHDRAWAL", "200.00", "", "14538.09"])
        writer.writerow(["01/28/2024", "MONTHLY RENT PAYMENT", "1500.00", "", "13038.09"])
        writer.writerow(["01/30/2024", "PHARMACY PURCHASE", "23.50", "", "13014.59"])

    print(f"  -> Created sample CSV: {filepath}")


if __name__ == "__main__":
    seed_all()
