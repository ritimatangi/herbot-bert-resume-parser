"""
parser.py – Orchestration Pipeline for HerBOT Resume Parser.

This module ties together extraction, preprocessing, NER, scoring, and
CSV storage into a single ``parse_resume()`` call.

Workflow:
    1. Extract raw text from the file (PDF / DOCX / image).
    2. Lightly preprocess the text for BERT NER.
    3. Run the NER model to extract entities.
    4. Score the candidate.
    5. Save the result as a new row in the CSV database.
"""

import os

import pandas as pd

from utils.extractor import extract_text
from utils.preprocess import preprocess_text, extract_email_regex
from utils.ner_model import ResumeNER
from utils.scoring import score_candidate
from utils.helpers import safe_join_list


# ===========================================================================
# Column schema for the CSV "database"
# ===========================================================================
CSV_COLUMNS = [
    "Name",
    "Email",
    "Skills",
    "Degree",
    "Company",
    "Experience",
    "Projects",
    "ResumeScore",
    "RawTextLength",
    "SourceFile",
]


# ===========================================================================
# Pipeline
# ===========================================================================

def parse_resume(file_path: str, csv_path: str = "output.csv") -> dict:
    """
    End-to-end resume parsing pipeline.

    Args:
        file_path: Path to the uploaded resume file.
        csv_path: Path to the CSV database file.

    Returns:
        Dictionary with all parsed fields including score.

    Raises:
        ValueError: If text extraction fails or no entities are found.
        FileNotFoundError: If the NER model is not available.
    """
    # 1. Extract raw text
    raw_text = extract_text(file_path)

    # 2. Light preprocessing (preserves structure for BERT)
    clean_text = preprocess_text(raw_text)

    # 3. NER
    ner = ResumeNER(model_dir="models/")
    ner.load_model()
    entities = ner.extract_entities(clean_text)

    # Regex fallback for email (already done inside ner_model, but double-check)
    if not entities.get("email"):
        entities["email"] = extract_email_regex(raw_text)

    # 4. Score
    scores = score_candidate(entities)

    # 5. Build result dict
    parsed_data = {
        "Name": entities.get("name", ""),
        "Email": entities.get("email", ""),
        "Skills": safe_join_list(entities.get("skills", [])),
        "Degree": safe_join_list(entities.get("degree", [])),
        "Company": safe_join_list(entities.get("company", [])),
        "Experience": safe_join_list(entities.get("experience", [])),
        "Projects": safe_join_list(entities.get("projects", [])),
        "ResumeScore": scores["total_score"],
        "RawTextLength": len(raw_text),
        "SourceFile": os.path.basename(file_path),
    }

    # 6. Save to CSV (skip duplicates)
    save_to_csv(parsed_data, csv_path=csv_path)

    # Attach score breakdown for UI display
    parsed_data["_score_breakdown"] = scores

    return parsed_data


# ===========================================================================
# CSV operations
# ===========================================================================

def convert_to_dataframe(parsed_data: dict) -> pd.DataFrame:
    """
    Convert a single parsed-data dictionary into a one-row DataFrame.

    Args:
        parsed_data: Dictionary with CSV_COLUMNS keys.

    Returns:
        pandas DataFrame with one row.
    """
    row = {col: parsed_data.get(col, "") for col in CSV_COLUMNS}
    return pd.DataFrame([row])


def save_to_csv(parsed_data: dict, csv_path: str = "output.csv") -> None:
    """
    Append a parsed resume record to the CSV database.

    - Creates the CSV with headers if it does not exist.
    - Skips the record if a candidate with the same email already exists.

    Args:
        parsed_data: Dictionary with CSV_COLUMNS keys.
        csv_path: Path to the CSV file.
    """
    email = parsed_data.get("Email", "").strip()

    if candidate_exists(email, csv_path):
        print(f"[INFO] Candidate with email '{email}' already exists – skipping.")
        return

    new_row = convert_to_dataframe(parsed_data)

    if os.path.isfile(csv_path):
        new_row.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        new_row.to_csv(csv_path, mode="w", header=True, index=False)


def load_candidates(csv_path: str = "output.csv") -> pd.DataFrame:
    """
    Load the full candidate database from CSV.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        DataFrame with all candidates, or an empty DataFrame if the file
        does not exist.
    """
    if not os.path.isfile(csv_path):
        return pd.DataFrame(columns=CSV_COLUMNS)
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return pd.DataFrame(columns=CSV_COLUMNS)


def candidate_exists(email: str, csv_path: str = "output.csv") -> bool:
    """
    Check if a candidate with the given email already exists in the CSV.

    Args:
        email: Email address to check.
        csv_path: Path to the CSV file.

    Returns:
        True if the email is found, False otherwise.
    """
    if not email:
        return False
    df = load_candidates(csv_path)
    if df.empty or "Email" not in df.columns:
        return False
    return email.lower() in df["Email"].str.lower().values
