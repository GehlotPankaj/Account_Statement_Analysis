"""
Document Processing Service
Handles ingestion of bank statements in PDF, CSV, Excel, and image formats.
Specially handles Indian bank statement PDFs with multi-line table cells.
"""

import os
import re
from typing import Optional, List

import pandas as pd
from app.utils.logger import app_logger
from app.utils.validators import get_file_type

logger = app_logger


class DocumentProcessor:
    """
    Multi-format document processor for bank statement ingestion.
    Supports PDF, CSV, Excel, and image-based documents.
    """

    def __init__(self):
        self._pdf_reader = None
        self._ocr_available = False
        self._check_dependencies()

    def _check_dependencies(self):
        """Check which processing backends are available."""
        try:
            import pdfplumber
            self._pdf_reader = "pdfplumber"
        except ImportError:
            try:
                import PyPDF2
                self._pdf_reader = "PyPDF2"
            except ImportError:
                logger.warning("No PDF reader available (pdfplumber or PyPDF2)")

        try:
            import pytesseract
            self._ocr_available = True
        except ImportError:
            logger.warning("pytesseract not available - OCR disabled")

    def detect_format(self, file_path: str) -> dict:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_type = get_file_type(file_path)
        size = os.path.getsize(file_path)

        structure = "text"
        if file_type in ("csv", "excel"):
            structure = "table"
        elif file_type == "pdf":
            structure = self._detect_pdf_structure(file_path)

        return {
            "type": file_type,
            "structure": structure,
            "size_bytes": size,
            "file_name": os.path.basename(file_path),
        }

    def _detect_pdf_structure(self, file_path: str) -> str:
        try:
            if self._pdf_reader == "pdfplumber":
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    if pdf.pages:
                        tables = pdf.pages[0].extract_tables()
                        return "table" if tables else "text"
            return "text"
        except Exception:
            return "text"

    def extract_tables_from_pdf(self, file_path: str) -> pd.DataFrame:
        """
        Extract transaction tables from Indian bank statement PDFs.
        Handles multi-line cells by splitting newline-delimited values
        and aligning them row-by-row.
        """
        import pdfplumber

        all_rows = []
        date_pattern = re.compile(r"^\d{2}\s+\w{3}\s+\d{2}$")

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if not tables:
                    continue

                for table in tables:
                    if len(table) < 2:
                        continue

                    header = table[0]
                    # Detect if this is a bank statement table
                    header_text = " ".join(str(h).lower() for h in header if h)
                    is_statement = any(kw in header_text for kw in
                                       ["date", "description", "withdrawal", "deposit", "balance",
                                        "debit", "credit", "narration", "particulars"])
                    if not is_statement:
                        continue

                    # Process data rows (multi-line cells)
                    for row in table[1:]:
                        if not row or all(not cell for cell in row):
                            continue

                        # Split each cell by newlines
                        cell_lines = []
                        for cell in row:
                            if cell:
                                cell_lines.append(str(cell).strip().split("\n"))
                            else:
                                cell_lines.append([""])

                        # Find the date column (first one with date-like values)
                        date_col_idx = 0
                        for idx, lines in enumerate(cell_lines):
                            if any(date_pattern.match(l.strip()) for l in lines):
                                date_col_idx = idx
                                break

                        # Split amounts by newlines too
                        date_lines = cell_lines[date_col_idx]

                        # Find description column (usually the longest text)
                        desc_col_idx = -1
                        max_len = 0
                        for idx, lines in enumerate(cell_lines):
                            total_text = sum(len(l) for l in lines)
                            if total_text > max_len and idx != date_col_idx:
                                max_len = total_text
                                desc_col_idx = idx

                        # Find deposit, withdrawal, balance columns from amounts
                        amount_cols = []
                        for idx, lines in enumerate(cell_lines):
                            if idx in (date_col_idx, desc_col_idx):
                                continue
                            text = " ".join(lines)
                            if re.search(r"[\d,]+\.?\d*", text):
                                amount_cols.append(idx)

                        # Parse individual transactions from multi-line cells
                        # Each date line = one transaction
                        current_date = None
                        desc_lines = cell_lines[desc_col_idx] if desc_col_idx >= 0 else [""]

                        # Build amount lists for deposit, withdrawal, balance
                        deposit_vals = []
                        withdrawal_vals = []
                        balance_vals = []

                        for idx in amount_cols:
                            vals = cell_lines[idx]
                            cleaned = [v.strip() for v in vals if v.strip()]
                            # Determine column type from header
                            hdr = str(header[idx]).lower() if idx < len(header) and header[idx] else ""
                            if "deposit" in hdr or "credit" in hdr or "cr" == hdr.strip():
                                deposit_vals = cleaned
                            elif "withdrawal" in hdr or "debit" in hdr or "dr" == hdr.strip():
                                withdrawal_vals = cleaned
                            elif "balance" in hdr:
                                balance_vals = cleaned
                            else:
                                # Guess based on position: last = balance, before = withdrawal
                                if not balance_vals:
                                    balance_vals = cleaned
                                elif not withdrawal_vals:
                                    withdrawal_vals = cleaned
                                elif not deposit_vals:
                                    deposit_vals = cleaned

                        # Match dates to amounts
                        txn_idx = 0
                        desc_buffer = []
                        for dl in date_lines:
                            dl = dl.strip()
                            if date_pattern.match(dl):
                                if current_date and desc_buffer:
                                    # Save previous transaction
                                    dep = deposit_vals[txn_idx] if txn_idx < len(deposit_vals) else ""
                                    wdr = withdrawal_vals[txn_idx] if txn_idx < len(withdrawal_vals) else ""
                                    bal = balance_vals[txn_idx] if txn_idx < len(balance_vals) else ""
                                    all_rows.append({
                                        "date": current_date,
                                        "description": " ".join(desc_buffer).strip(),
                                        "deposit": dep,
                                        "withdrawal": wdr,
                                        "balance": bal,
                                    })
                                    txn_idx += 1
                                    desc_buffer = []
                                current_date = dl

                        # Capture the last transaction
                        if current_date:
                            dep = deposit_vals[txn_idx] if txn_idx < len(deposit_vals) else ""
                            wdr = withdrawal_vals[txn_idx] if txn_idx < len(withdrawal_vals) else ""
                            bal = balance_vals[txn_idx] if txn_idx < len(balance_vals) else ""
                            desc_text = " ".join(desc_buffer).strip() if desc_buffer else " ".join(desc_lines).strip()
                            all_rows.append({
                                "date": current_date,
                                "description": desc_text,
                                "deposit": dep,
                                "withdrawal": wdr,
                                "balance": bal,
                            })

                logger.debug(f"Processed PDF page {page_num + 1}/{len(pdf.pages)}")

        if all_rows:
            df = pd.DataFrame(all_rows)
            logger.info(f"Extracted {len(df)} transactions from PDF tables")
            return df
        return None

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text content from a PDF file."""
        logger.info(f"Extracting text from PDF: {file_path}")

        if self._pdf_reader == "pdfplumber":
            return self._extract_with_pdfplumber(file_path)
        elif self._pdf_reader == "PyPDF2":
            return self._extract_with_pypdf2(file_path)
        else:
            raise RuntimeError("No PDF processing library available")

    def _extract_with_pdfplumber(self, file_path: str) -> str:
        import pdfplumber

        text_parts = []
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    text_parts.append(text)
                logger.debug(f"Processed PDF page {i + 1}/{len(pdf.pages)}")

        return "\n".join(text_parts)

    def _extract_with_pypdf2(self, file_path: str) -> str:
        import PyPDF2

        text_parts = []
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
        return "\n".join(text_parts)

    def extract_text_from_image(self, file_path: str) -> str:
        if not self._ocr_available:
            raise RuntimeError("Tesseract OCR is not available")

        import pytesseract
        from PIL import Image

        logger.info(f"Running OCR on image: {file_path}")
        image = Image.open(file_path)
        if image.mode != "L":
            image = image.convert("L")
        text = pytesseract.image_to_string(image, config="--psm 6")
        return text.strip()

    def parse_csv(self, file_path: str) -> pd.DataFrame:
        logger.info(f"Parsing CSV: {file_path}")
        for delimiter in [",", ";", "\t", "|"]:
            try:
                df = pd.read_csv(
                    file_path, delimiter=delimiter,
                    encoding="utf-8", on_bad_lines="skip",
                )
                if len(df.columns) >= 2:
                    return df
            except Exception:
                continue
        return pd.read_csv(file_path, on_bad_lines="skip")

    def parse_excel(self, file_path: str) -> pd.DataFrame:
        logger.info(f"Parsing Excel: {file_path}")
        return pd.read_excel(file_path, engine="openpyxl")

    def process_file(self, file_path: str) -> dict:
        """
        Main entry point: detect format and extract content.
        For PDFs, uses text extraction (best for Indian bank statements).
        """
        info = self.detect_format(file_path)
        result = {"type": info["type"], "metadata": info, "text": None, "dataframe": None}

        if info["type"] == "pdf":
            result["text"] = self.extract_text_from_pdf(file_path)
        elif info["type"] == "image":
            result["text"] = self.extract_text_from_image(file_path)
        elif info["type"] == "csv":
            result["dataframe"] = self.parse_csv(file_path)
        elif info["type"] == "excel":
            result["dataframe"] = self.parse_excel(file_path)

        logger.info(f"Processed {info['type']} file: {info['file_name']}")
        return result
