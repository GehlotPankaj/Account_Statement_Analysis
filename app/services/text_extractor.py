"""
Text Extraction Service
OCR pipeline, text cleaning, and table structure detection.
"""

import re
from typing import List, Optional
from app.utils.logger import app_logger

logger = app_logger


class TextExtractor:
    """
    Cleans and structures raw text extracted from documents.
    Handles common OCR noise, normalizes whitespace, and detects table layouts.
    """

    # Common OCR noise patterns
    NOISE_PATTERNS = [
        r"[^\S\n]+",            # Collapse multiple spaces
        r"\n{3,}",              # Collapse excessive newlines
    ]

    def __init__(self):
        pass

    def clean_text(self, raw_text: str) -> str:
        """
        Clean raw extracted text: remove noise, normalize whitespace.
        """
        if not raw_text:
            return ""

        text = raw_text
        # Remove common page artifacts
        text = re.sub(r"Page \d+ of \d+", "", text)
        text = re.sub(r"Statement Page \d+", "", text)

        # Normalize whitespace
        text = re.sub(r"[ \t]+", " ", text)     # Multiple spaces → single
        text = re.sub(r"\n{3,}", "\n\n", text)  # Excessive newlines

        # Remove leading/trailing whitespace per line
        lines = [line.strip() for line in text.splitlines()]
        text = "\n".join(lines)

        return text.strip()

    def detect_table_lines(self, text: str) -> List[str]:
        """
        Detect lines that look like table rows (date + description + amount).
        Returns lines that match common financial statement patterns.
        """
        table_lines = []
        # Pattern: starts with a date-like string
        date_pattern = re.compile(
            r"^\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})"
        )
        for line in text.splitlines():
            if date_pattern.match(line.strip()):
                table_lines.append(line.strip())
        return table_lines

    def extract_key_value_pairs(self, text: str) -> dict:
        """
        Extract key-value pairs from text (e.g., 'Account Number: 12345').
        """
        pairs = {}
        kv_pattern = re.compile(
            r"([\w\s]+?)\s*[:=]\s*(.+?)(?:\n|$)"
        )
        for match in kv_pattern.finditer(text):
            key = match.group(1).strip().lower().replace(" ", "_")
            value = match.group(2).strip()
            if key and value:
                pairs[key] = value
        return pairs

    def extract_amounts(self, text: str) -> List[float]:
        """
        Extract all monetary amounts from text.
        """
        amount_pattern = re.compile(
            r"[\$€£₹]?\s*-?\d{1,3}(?:[,.\s]\d{3})*(?:[.,]\d{2})\b"
        )
        amounts = []
        for match in amount_pattern.finditer(text):
            try:
                val = match.group()
                # Clean up
                val = re.sub(r"[\$€£₹\s]", "", val)
                if "," in val and "." in val:
                    if val.rindex(",") > val.rindex("."):
                        val = val.replace(".", "").replace(",", ".")
                    else:
                        val = val.replace(",", "")
                elif "," in val:
                    parts = val.split(",")
                    if len(parts[-1]) == 2:
                        val = val.replace(",", ".")
                    else:
                        val = val.replace(",", "")
                amounts.append(float(val))
            except (ValueError, IndexError):
                continue
        return amounts

    def split_into_sections(self, text: str) -> dict:
        """
        Split statement text into logical sections.
        Returns dict with section names as keys.
        """
        sections = {"header": "", "transactions": "", "summary": ""}

        lines = text.splitlines()
        total_lines = len(lines)

        if total_lines < 5:
            sections["transactions"] = text
            return sections

        # Heuristic: first 10% = header, last 10% = summary, rest = transactions
        header_end = max(3, total_lines // 10)
        summary_start = min(total_lines - 3, total_lines - total_lines // 10)

        sections["header"] = "\n".join(lines[:header_end])
        sections["transactions"] = "\n".join(lines[header_end:summary_start])
        sections["summary"] = "\n".join(lines[summary_start:])

        return sections
