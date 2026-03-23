"""
helpers.py – General-Purpose Utility Functions for HerBOT Resume Parser.

This module contains small, reusable helpers used across the project:
- List/string conversion for CSV storage
- File I/O for JSON data
- Directory creation
- Experience-year extraction from free text
"""

import json
import os
import re


def safe_join_list(value) -> str:
    """
    Convert a list (or any value) to a comma-separated string for CSV storage.

    Args:
        value: A list, string, or other type.

    Returns:
        Comma-separated string.  If already a string, returns as-is.
        If None or empty, returns empty string.
    """
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip()


def safe_split_skills(value) -> list[str]:
    """
    Convert a comma-separated string back to a list of skill strings.

    Args:
        value: Comma-separated string or list.

    Returns:
        List of stripped, non-empty strings.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [s.strip() for s in value if str(s).strip()]
    if isinstance(value, str):
        return [s.strip() for s in value.split(",") if s.strip()]
    return []


def ensure_directory(path: str) -> None:
    """
    Create a directory (and parents) if it does not already exist.

    Args:
        path: Directory path to ensure.
    """
    os.makedirs(path, exist_ok=True)


def read_json(path: str) -> dict | list:
    """
    Read and parse a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON content (dict or list).

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data) -> None:
    """
    Write data to a JSON file with pretty formatting.

    Args:
        path: Destination file path.
        data: Serialisable Python object.
    """
    ensure_directory(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def clean_list(items: list) -> list[str]:
    """
    Remove empty strings, None values, and duplicates from a list while
    preserving order.

    Args:
        items: Input list.

    Returns:
        Cleaned, deduplicated list.
    """
    seen = set()
    result = []
    for item in items:
        if item is None:
            continue
        s = str(item).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            result.append(s)
    return result


def extract_years_of_experience(text_list_or_string) -> float:
    """
    Parse years of experience from free-text strings like
    "3 years", "2+ years of experience", "1.5 yrs".

    Args:
        text_list_or_string: A string or list of strings to scan.

    Returns:
        Maximum number of years found (float), or 0.0 if none detected.
    """
    if isinstance(text_list_or_string, list):
        combined = " ".join(str(x) for x in text_list_or_string)
    else:
        combined = str(text_list_or_string)

    # Match patterns like "3 years", "2+ years", "1.5 yrs", "10 yr"
    pattern = r"(\d+\.?\d*)\s*\+?\s*(?:years?|yrs?|yr)"
    matches = re.findall(pattern, combined, re.IGNORECASE)

    if matches:
        return max(float(m) for m in matches)
    return 0.0
