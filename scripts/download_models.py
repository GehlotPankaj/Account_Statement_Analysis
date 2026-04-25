"""
Download/check required models and data.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def download_models():
    """Download required NLP models."""
    print("Checking and downloading required models...")

    # spaCy model
    try:
        import spacy
        try:
            spacy.load("en_core_web_sm")
            print("  ✓ spaCy en_core_web_sm already installed")
        except OSError:
            print("  → Downloading spaCy en_core_web_sm...")
            os.system(f"{sys.executable} -m spacy download en_core_web_sm")
            print("  ✓ spaCy model downloaded")
    except ImportError:
        print("  ⚠ spaCy not installed — skipping NLP model download")

    # NLTK data
    try:
        import nltk
        nltk.download("punkt", quiet=True)
        nltk.download("stopwords", quiet=True)
        nltk.download("averaged_perceptron_tagger", quiet=True)
        print("  ✓ NLTK data downloaded")
    except ImportError:
        print("  ⚠ NLTK not installed — skipping")

    # Ensure model directories exist
    os.makedirs("app/static/models", exist_ok=True)
    print("  ✓ Model directories ready")
    print("\nDone!")


if __name__ == "__main__":
    download_models()
