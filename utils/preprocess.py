"""
preprocess.py – Text Preprocessing Module for HerBOT Resume Parser.

This module cleans and normalises raw text extracted from resumes so that
downstream NLP models (especially BERT NER) receive consistent input.

IMPORTANT NOTE ON OVER-CLEANING:
    BERT-based models work with full, natural text. Aggressive removal of
    stopwords or punctuation *before* feeding text to BERT can hurt
    performance because the model was pre-trained on complete sentences.
    Therefore this module provides TWO paths:
        1. preprocess_text()  – light cleaning suitable for BERT input.
        2. deep_clean_text()  – heavier cleaning for keyword matching,
           scoring, or classical NLP tasks (TF-IDF, etc.).

Always prefer the light-clean path for BERT NER inference.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Ensure NLTK data is available (download only if missing)
# ---------------------------------------------------------------------------

def ensure_nltk_resources() -> None:
    """
    Ensure required NLTK resources exist locally.

    Uses explicit resource paths to avoid invalid dynamic path construction.
    """
    resources = {
        "punkt": "tokenizers/punkt",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }

    for resource_name, resource_path in resources.items():
        try:
            nltk.data.find(resource_path)
        except (LookupError, OSError):
            nltk.download(resource_name, quiet=True)


ensure_nltk_resources()

# Cache expensive objects at module level
_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


# ===========================================================================
# Regex helpers – extract structured fields BEFORE cleaning strips them
# ===========================================================================

def extract_email_regex(text: str) -> str:
    """
    Extract the first email address from raw text using regex.

    Args:
        text: Raw (uncleaned) text.

    Returns:
        First email found, or empty string.
    """
    match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    return match.group(0) if match else ""


def extract_phone_regex(text: str) -> str:
    """
    Extract the first phone number from raw text using regex.

    Handles formats like:
        +1-234-567-8901, (234) 567-8901, 234.567.8901, 2345678901

    Args:
        text: Raw (uncleaned) text.

    Returns:
        First phone number found, or empty string.
    """
    pattern = r"[\+]?[\d]{0,3}[\s\-\.]?[\(]?\d{2,4}[\)]?[\s\-\.]?\d{3,4}[\s\-\.]?\d{3,4}"
    match = re.search(pattern, text)
    return match.group(0).strip() if match else ""


# ===========================================================================
# Light preprocessing (for BERT NER input)
# ===========================================================================

def preprocess_text(text: str) -> str:
    """
    Apply light cleaning suitable for BERT-based NER.

    Steps:
        1. Normalize whitespace (collapse multiple spaces/newlines).
        2. Strip leading/trailing whitespace.
        3. Standardize unicode dashes and quotes.

    Why light? BERT was pre-trained on natural text; removing stopwords
    or punctuation damages the token-context that BERT relies on.

    Args:
        text: Raw extracted text.

    Returns:
        Lightly cleaned text string.
    """
    text = standardize_text(text)
    text = normalize_whitespace(text)
    return text.strip()


def preprocess_for_ner(text: str) -> str:
    """
    Alias for preprocess_text().

    Makes intent explicit: use this when preparing text for BERT NER.
    Heavy cleaning (stopword removal, lemmatization) must NOT be applied
    before BERT inference.
    """
    return preprocess_text(text)


# ===========================================================================
# Heavy preprocessing (for scoring / matching / classical NLP)
# ===========================================================================

def deep_clean_text(text: str) -> str:
    """
    Heavy cleaning pipeline returning a lowercased, lemmatized string
    with stopwords and most punctuation removed.

    Use this for keyword scoring, TF-IDF, or skill matching — not for
    BERT NER input.

    Args:
        text: Raw or lightly cleaned text.

    Returns:
        Deeply cleaned text string.
    """
    text = standardize_text(text)
    text = normalize_whitespace(text)
    text = clean_special_characters(text)
    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)


# ===========================================================================
# Individual preprocessing steps
# ===========================================================================

def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces, tabs, and newlines into single spaces."""
    return re.sub(r"\s+", " ", text)


def clean_special_characters(text: str) -> str:
    """
    Remove special characters that are not useful for NLP while keeping
    letters, digits, and basic punctuation.
    """
    return re.sub(r"[^a-zA-Z0-9\s.,\-]", " ", text)


def tokenize_text(text: str) -> list[str]:
    """Tokenize text into a list of word tokens using NLTK."""
    return word_tokenize(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove English stopwords from a token list."""
    return [t for t in tokens if t not in _STOPWORDS and t not in string.punctuation]


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Lemmatize each token to its base form."""
    return [_LEMMATIZER.lemmatize(t) for t in tokens]


def standardize_text(text: str) -> str:
    """
    Normalize common unicode variants:
        - smart quotes -> straight quotes
        - em/en dashes -> hyphens
        - non-breaking spaces -> normal spaces
    """
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text