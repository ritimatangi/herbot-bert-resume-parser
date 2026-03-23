"""
scoring.py – Resume Scoring Module for HerBOT Resume Parser.

This module assigns a composite score (0–100) to a parsed resume based on:
    1. **Skills score** (max 40 pts)  – more distinct skills = higher score.
    2. **Degree score** (max 30 pts)  – higher degree level = more points.
    3. **Experience score** (max 30 pts) – more years = more points (capped).

The scoring is intentionally simple and transparent so that HR users can
understand and explain the ranking.
"""

import re
from utils.helpers import extract_years_of_experience


# ===========================================================================
# Main scoring function
# ===========================================================================

def score_candidate(parsed_data: dict) -> dict:
    """
    Compute a composite resume score and detailed breakdown.

    Args:
        parsed_data: Structured entity dictionary from NER, containing at
                     least keys: skills, degree, experience.

    Returns:
        Dictionary::

            {
                "total_score": int,
                "skill_score": int,
                "degree_score": int,
                "experience_score": int,
            }
    """
    skills = parsed_data.get("skills", [])
    degree_list = parsed_data.get("degree", [])
    experience_list = parsed_data.get("experience", [])

    sk = score_skills(skills)
    dg = score_degree(degree_list)
    ex = score_experience(experience_list)

    total = min(sk + dg + ex, 100)  # cap at 100

    return {
        "total_score": total,
        "skill_score": sk,
        "degree_score": dg,
        "experience_score": ex,
    }


# ===========================================================================
# Component scorers
# ===========================================================================

def score_skills(skills: list[str]) -> int:
    """
    Score based on the number of distinct skills detected.

    Scoring logic (max 40):
        - Each unique skill contributes 5 points, up to a ceiling of 40.

    Args:
        skills: List of skill strings.

    Returns:
        Skill sub-score (0–40).
    """
    if not skills:
        return 0
    unique_skills = set(s.lower().strip() for s in skills if s.strip())
    return min(len(unique_skills) * 5, 40)


def score_degree(degree_list: list[str]) -> int:
    """
    Score based on the highest academic degree detected.

    Scoring logic (max 30):
        - PhD / Doctorate  → 30
        - Master's (M.Tech, M.S., MBA, etc.) → 25
        - Bachelor's (B.Tech, B.Sc., B.E., etc.) → 20
        - Diploma / Associate → 10
        - None detected → 0

    The function scans all degree strings and returns the best match.

    Args:
        degree_list: List of degree entity strings.

    Returns:
        Degree sub-score (0–30).
    """
    if not degree_list:
        return 0

    combined = " ".join(degree_list).lower()

    # Check from highest to lowest
    if _matches_any(combined, ["phd", "ph.d", "doctorate", "doctoral"]):
        return 30
    if _matches_any(combined, [
        "master", "m.tech", "mtech", "m.s.", "ms ", "mba", "m.sc", "msc",
        "m.e.", "me ", "m.a.", "ma ",
    ]):
        return 25
    if _matches_any(combined, [
        "bachelor", "b.tech", "btech", "b.sc", "bsc", "b.e.", "be ",
        "b.a.", "ba ", "b.com", "bcom",
    ]):
        return 20
    if _matches_any(combined, ["diploma", "associate", "certificate"]):
        return 10

    return 0


def score_experience(experience_list: list[str]) -> int:
    """
    Score based on parsed years of experience.

    Scoring logic (max 30):
        - Each year of experience contributes 5 points, capped at 30.

    Args:
        experience_list: List of experience entity strings
                         (e.g. ["3 years at Google", "2+ years ML"]).

    Returns:
        Experience sub-score (0–30).
    """
    years = extract_years_of_experience(experience_list)
    return min(int(years * 5), 30)


# ===========================================================================
# Internal helpers
# ===========================================================================

def _matches_any(text: str, keywords: list[str]) -> bool:
    """Return True if any keyword is found in text."""
    return any(kw in text for kw in keywords)
