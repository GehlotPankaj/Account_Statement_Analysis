"""
Transaction Parser
Extracts individual transactions from raw text or DataFrames.
Handles Indian bank statement PDFs with multi-line descriptions.
"""

import re
from datetime import date, datetime
from typing import List, Optional, Dict

import pandas as pd
from app.utils.helpers import parse_date_flexible
from app.utils.validators import validate_amount
from app.utils.logger import app_logger

logger = app_logger

# Indian bank date pattern: "DD Mon YY" (e.g. "04 Jul 19")
INDIAN_DATE_RE = re.compile(r"(\d{2}\s+\w{3}\s+\d{2})")
# Amount pattern: comma-separated Indian format like 7,800.00 or 67,148.00
AMOUNT_RE = re.compile(r"([\d,]+\.\d{2})")
# Line that starts with a date (new transaction)
DATE_LINE_RE = re.compile(r"^\d{2}\s+\w{3}\s+\d{2}\s+\d{2}\s+\w{3}\s+\d{2}\s+")
# Single date at line start
SINGLE_DATE_RE = re.compile(r"^\d{2}\s+\w{3}\s+\d{2}\s+")


class TransactionParser:
    """
    Parse raw text or DataFrames into structured transaction records.
    Handles Indian bank statement PDFs with multi-line descriptions,
    varied date/amount conventions, and multiple formats.
    """

    # Generic regex patterns for transaction lines
    TRANSACTION_PATTERNS = [
        # Date  Description  Debit  Credit  Balance
        re.compile(
            r"(?P<date>\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\s+"
            r"(?P<desc>.+?)\s+"
            r"(?P<debit>[\d,]+\.\d{2})?\s*"
            r"(?P<credit>[\d,]+\.\d{2})?\s*"
            r"(?P<balance>[\d,]+\.\d{2})?\s*$"
        ),
        # Date  Description  Amount (positive = credit, negative = debit)
        re.compile(
            r"(?P<date>\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\s+"
            r"(?P<desc>.+?)\s+"
            r"(?P<amount>-?[$\u20ac\u00a3\u20b9]?\s*[\d,]+\.\d{2})\s*$"
        ),
        # Date  Description  Amount
        re.compile(
            r"(?P<date>\d{4}[/\-]\d{2}[/\-]\d{2})\s+"
            r"(?P<desc>.+?)\s+"
            r"(?P<amount>-?[\d,]+\.?\d*)\s*$"
        ),
    ]

    def __init__(self):
        pass

    def parse_transactions(self, text: str, format_type: str = "text") -> List[dict]:
        """
        Extract transactions from raw text.
        Tries Indian bank format first, then falls back to generic parsing.
        """
        if not text:
            return []

        # Try Indian bank format first (DD Mon YY DD Mon YY DESCRIPTION AMOUNTS)
        transactions = self._parse_indian_bank_text(text)
        if transactions:
            logger.info(f"Parsed {len(transactions)} transactions (Indian bank format)")
            return transactions

        # Fallback: generic line-by-line parsing
        transactions = []
        lines = text.strip().splitlines()
        for line in lines:
            line = line.strip()
            if not line or len(line) < 10:
                continue
            txn = self._parse_line(line)
            if txn:
                transactions.append(txn)

        logger.info(f"Parsed {len(transactions)} transactions from text")
        return transactions

    def _parse_indian_bank_text(self, text: str) -> List[dict]:
        """
        Parse Indian bank statement text format.
        
        Format:
            DD Mon YY DD Mon YY DESCRIPTION  DEPOSIT/WITHDRAWAL  BALANCE
            continuation description line
            continuation description line
            DD Mon YY DD Mon YY next transaction...
        
        Amounts appear on the right side of lines with amounts.
        Lines without dates are continuation of the previous transaction's description.
        """
        lines = text.strip().splitlines()
        transactions = []
        current_txn = None
        
        # Check if this looks like an Indian bank statement
        date_line_count = sum(1 for l in lines if DATE_LINE_RE.match(l.strip()))
        if date_line_count < 2:
            return []  # Not an Indian bank format

        for line in lines:
            line = line.strip()
            if not line or len(line) < 5:
                continue

            # Skip header lines
            if any(kw in line.lower() for kw in ["date", "description", "cheque", "page ", "reward point",
                                                    "scheme", "opening", "closing", "statement for",
                                                    "mr ", "mrs ", "account number"]):
                if not DATE_LINE_RE.match(line):
                    continue

            # Check if line starts with date pattern (new transaction)
            if DATE_LINE_RE.match(line):
                # Save previous transaction
                if current_txn and current_txn.get("amount", 0) > 0:
                    transactions.append(current_txn)

                # Parse the new transaction line
                current_txn = self._parse_indian_date_line(line)

            elif SINGLE_DATE_RE.match(line) and current_txn is None:
                # Some lines have single date (like BALANCE FORWARD)
                current_txn = self._parse_indian_date_line(line)

            elif current_txn is not None:
                # Continuation line — may contain amounts or just description
                amounts_in_line = AMOUNT_RE.findall(line)
                
                if amounts_in_line:
                    # This line has amounts — extract description part and amounts
                    desc_part = AMOUNT_RE.sub("", line).strip()
                    if desc_part:
                        current_txn["description"] += " " + desc_part
                    
                    # Parse amounts — could be deposit/withdrawal and/or balance
                    for amt_str in amounts_in_line:
                        amt = self._parse_amount(amt_str)
                        if amt > 0:
                            if current_txn.get("balance") is None:
                                # Last amount is usually balance
                                current_txn["balance"] = amt
                            elif current_txn.get("amount", 0) == 0:
                                current_txn["amount"] = amt
                else:
                    # Pure description continuation
                    # Skip noise like page numbers, long reference numbers
                    clean = line.strip()
                    if clean and not clean.startswith("Page ") and len(clean) > 2:
                        current_txn["description"] += " " + clean

        # Don't forget the last transaction
        if current_txn and current_txn.get("amount", 0) > 0:
            transactions.append(current_txn)

        # Clean up descriptions
        for txn in transactions:
            txn["description"] = self._clean_indian_description(txn["description"])

        # Filter out BALANCE FORWARD entries with no real amount
        transactions = [t for t in transactions if t.get("amount", 0) > 0]

        return transactions

    def _clean_indian_description(self, desc: str) -> str:
        """
        Clean noise from Indian bank transaction descriptions.
        Removes UPI IDs, NEFT/IMPS prefixes, and extracts merchant names.
        """
        # Remove BALANCE FORWARD prefix
        desc = re.sub(r"^BALANCE\s+FORWARD\s*", "", desc).strip()
        if not desc:
            return "BALANCE FORWARD"

        # Remove common prefixes
        desc = re.sub(r"^(UPI|IMPS|NEFT|RTGS|ACH|POS|ATM)\s*[/|-]?\s*", "", desc, flags=re.IGNORECASE)

        # Remove UPI IDs (e.g., 919538067344/)
        desc = re.sub(r"\b\d{10,12}[/]?\s*", "", desc)
        
        # Remove specific bank patterns
        desc = re.sub(r"(/|@)\w+\s*", " ", desc)  # Remove /bank or @bank
        desc = re.sub(r"\b[A-Z]{4}0\d{6}\b", "", desc)  # Remove IFSC-like codes

        # Clean up UPI merchant formatting (e.g., "PAYTM/ADD-MONEY" -> "PAYTM ADD-MONEY")
        desc = desc.replace("/", " ").replace("-", " ")

        # Collapse whitespace
        desc = re.sub(r"\s+", " ", desc).strip()

        # Specific fixes for common merchants
        if "AMAZON" in desc.upper(): return "AMAZON SHOPPING"
        if "FLIPKART" in desc.upper(): return "FLIPKART SHOPPING"
        if "SWIGGY" in desc.upper(): return "SWIGGY FOOD DELIVERY"
        if "ZOMATO" in desc.upper(): return "ZOMATO DINING"
        if "UBER" in desc.upper(): return "UBER RIDE"
        if "OLA" in desc.upper(): return "OLA RIDE"
        if "NETFLIX" in desc.upper(): return "NETFLIX SUBSCRIPTION"
        if "SPOTIFY" in desc.upper(): return "SPOTIFY SUBSCRIPTION"
        if "PAYTM" in desc.upper(): return "PAYTM WALLET"
        if "AIRTEL" in desc.upper(): return "AIRTEL RECHARGE"
        if "JIO" in desc.upper(): return "JIO RECHARGE"
        if "ZERODHA" in desc.upper(): return "ZERODHA INVESTMENT"
        
        # Truncate very long descriptions
        if len(desc) > 200:
            desc = desc[:200] + "..."
            
        return desc

    def _parse_indian_date_line(self, line: str) -> Optional[dict]:
        """Parse a line that starts with an Indian date pattern."""
        # Extract dates (DD Mon YY DD Mon YY)
        dates = INDIAN_DATE_RE.findall(line)
        if not dates:
            return None

        # Use the value date (second date if available, else first)
        date_str = dates[1] if len(dates) > 1 else dates[0]
        txn_date = parse_date_flexible(date_str)
        if not txn_date:
            return None

        # Remove the date parts from the line to get description + amounts
        remaining = line
        for d in dates:
            remaining = remaining.replace(d, "", 1)
        remaining = remaining.strip()

        # Extract amounts from right side
        amounts = AMOUNT_RE.findall(remaining)
        desc_part = AMOUNT_RE.sub("", remaining).strip()

        # Determine transaction type and amounts
        amount = 0.0
        balance = None
        txn_type = "debit"

        if len(amounts) >= 2:
            # Last amount is usually balance, first is transaction amount
            balance = self._parse_amount(amounts[-1])
            amount = self._parse_amount(amounts[0])
            # If there are 3 amounts: deposit, withdrawal, balance
            if len(amounts) >= 3:
                balance = self._parse_amount(amounts[-1])
                # Check if it's a deposit or withdrawal
                deposit = self._parse_amount(amounts[0])
                withdrawal = self._parse_amount(amounts[1])
                if deposit > 0 and withdrawal == 0:
                    amount = deposit
                    txn_type = "credit"
                elif withdrawal > 0:
                    amount = withdrawal
                    txn_type = "debit"
        elif len(amounts) == 1:
            # Single amount — could be balance for BALANCE FORWARD
            val = self._parse_amount(amounts[0])
            if "BALANCE FORWARD" in remaining.upper():
                balance = val
                amount = 0
            else:
                amount = val

        return {
            "transaction_date": txn_date,
            "description": desc_part,
            "amount": amount,
            "transaction_type": txn_type,
            "balance": balance,
            "raw_text": line,
        }

    def _parse_amount(self, amount_str: str) -> float:
        """Parse Indian comma-separated amount like '7,800.00' to float."""
        try:
            return float(amount_str.replace(",", ""))
        except (ValueError, AttributeError):
            return 0.0

    def parse_dataframe(self, df: pd.DataFrame) -> List[dict]:
        """Extract transactions from a pandas DataFrame (CSV/Excel)."""
        if df is None or df.empty:
            return []

        # Normalize column names
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        col_map = self._detect_columns(df)
        transactions = []

        for _, row in df.iterrows():
            try:
                txn = self._row_to_transaction(row, col_map)
                if txn:
                    transactions.append(txn)
            except Exception as e:
                logger.debug(f"Skipping row: {e}")
                continue

        logger.info(f"Parsed {len(transactions)} transactions from DataFrame")
        return transactions

    def _parse_line(self, line: str) -> Optional[dict]:
        """Try each regex pattern to parse a transaction line."""
        for pattern in self.TRANSACTION_PATTERNS:
            match = pattern.match(line)
            if match:
                groups = match.groupdict()
                return self._build_transaction(groups, line)
        return None

    def _build_transaction(self, groups: dict, raw_text: str) -> Optional[dict]:
        """Build a transaction dict from regex match groups."""
        txn_date = parse_date_flexible(groups.get("date", ""))
        if not txn_date:
            return None

        desc = groups.get("desc", "").strip()
        if not desc:
            return None

        amount = 0.0
        txn_type = "debit"

        if "debit" in groups and groups["debit"]:
            amount = validate_amount(groups["debit"]) or 0.0
            txn_type = "debit"
        elif "credit" in groups and groups["credit"]:
            amount = validate_amount(groups["credit"]) or 0.0
            txn_type = "credit"
        elif "amount" in groups:
            amount = validate_amount(groups["amount"]) or 0.0
            if amount < 0:
                txn_type = "debit"
                amount = abs(amount)
            else:
                txn_type = "credit"

        if amount == 0.0:
            return None

        balance = None
        if "balance" in groups and groups["balance"]:
            balance = validate_amount(groups["balance"])

        return {
            "transaction_date": txn_date,
            "description": desc,
            "amount": amount,
            "transaction_type": txn_type,
            "balance": balance,
            "raw_text": raw_text,
        }

    def _detect_columns(self, df: pd.DataFrame) -> dict:
        """Auto-detect which DataFrame columns map to transaction fields."""
        col_map = {}
        columns = list(df.columns)

        date_keywords = ["date", "txn_date", "transaction_date", "posted", "value_date"]
        for col in columns:
            if any(kw in col for kw in date_keywords):
                col_map["date"] = col
                break
        if "date" not in col_map and columns:
            col_map["date"] = columns[0]

        desc_keywords = ["description", "desc", "narration", "particulars", "details", "memo"]
        for col in columns:
            if any(kw in col for kw in desc_keywords):
                col_map["description"] = col
                break
        if "description" not in col_map and len(columns) > 1:
            col_map["description"] = columns[1]

        for col in columns:
            if "debit" in col or "withdrawal" in col or col == "dr":
                col_map["debit"] = col
            elif "credit" in col or "deposit" in col or col == "cr":
                col_map["credit"] = col
            elif "amount" in col:
                col_map["amount"] = col

        balance_keywords = ["balance", "closing_balance", "running_balance"]
        for col in columns:
            if any(kw in col for kw in balance_keywords):
                col_map["balance"] = col
                break

        return col_map

    def _row_to_transaction(self, row: pd.Series, col_map: dict) -> Optional[dict]:
        """Convert a DataFrame row to a transaction dict."""
        date_val = row.get(col_map.get("date"))
        if pd.isna(date_val):
            return None

        if isinstance(date_val, (datetime, date)):
            txn_date = date_val if isinstance(date_val, date) else date_val.date()
        else:
            txn_date = parse_date_flexible(str(date_val))

        if not txn_date:
            return None

        desc = str(row.get(col_map.get("description", ""), "")).strip()
        if not desc or desc == "nan":
            return None

        amount = 0.0
        txn_type = "debit"

        if "debit" in col_map and "credit" in col_map:
            debit = row.get(col_map["debit"])
            credit = row.get(col_map["credit"])
            if pd.notna(debit) and float(debit) != 0:
                amount = abs(float(debit))
                txn_type = "debit"
            elif pd.notna(credit) and float(credit) != 0:
                amount = abs(float(credit))
                txn_type = "credit"
        elif "amount" in col_map:
            val = row.get(col_map["amount"])
            if pd.notna(val):
                amount = float(val)
                txn_type = "debit" if amount < 0 else "credit"
                amount = abs(amount)

        if amount == 0.0:
            return None

        balance = None
        if "balance" in col_map:
            bal = row.get(col_map["balance"])
            if pd.notna(bal):
                balance = float(bal)

        return {
            "transaction_date": txn_date,
            "description": desc,
            "amount": round(amount, 2),
            "transaction_type": txn_type,
            "balance": balance,
            "raw_text": " | ".join(str(v) for v in row.values if pd.notna(v)),
        }

    def extract_statement_info(self, text: str) -> dict:
        """Extract high-level statement info: bank name, account number, period."""
        info = {
            "bank_name": None,
            "account_number": None,
            "opening_balance": None,
            "closing_balance": None,
            "period_start": None,
            "period_end": None,
        }

        bank_patterns = [
            r"(?i)(HDFC|ICICI|SBI|AXIS|KOTAK|PNB|BOB|CANARA|UNION|YES|IndusInd|VIJAYA|INDIAN|IOB|FEDERAL|KARNATAKA|SYNDICATE)\s*BANK",
            r"(?i)(Chase|Wells\s*Fargo|Bank\s*of\s*America|Citibank|Capital\s*One|HSBC|Barclays)",
        ]
        for pattern in bank_patterns:
            match = re.search(pattern, text)
            if match:
                info["bank_name"] = match.group(0).strip()
                break

        acct_match = re.search(r"(?i)(?:account|a/c)\s*(?:no|number|#)?\s*[:\.]?\s*([\dXx*]+[-\s]?[\dXx*]+)", text)
        if acct_match:
            info["account_number"] = acct_match.group(1).strip()

        open_match = re.search(r"(?i)opening\s*balance\s*[:\.]?\s*([\d,]+\.?\d*)", text)
        if open_match:
            info["opening_balance"] = validate_amount(open_match.group(1))

        close_match = re.search(r"(?i)closing\s*balance\s*[:\.]?\s*([\d,]+\.?\d*)", text)
        if close_match:
            info["closing_balance"] = validate_amount(close_match.group(1))

        period_match = re.search(
            r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\s*(?:to|--|-)\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
            text
        )
        if period_match:
            info["period_start"] = parse_date_flexible(period_match.group(1))
            info["period_end"] = parse_date_flexible(period_match.group(2))

        return info

    def normalize_amount(self, amount_str: str) -> float:
        result = validate_amount(amount_str)
        return result if result is not None else 0.0

    def parse_date(self, date_str: str) -> Optional[date]:
        return parse_date_flexible(date_str)
