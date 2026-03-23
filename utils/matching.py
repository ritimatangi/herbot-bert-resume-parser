"""
matching.py – Candidate Matching & Filtering for HerBOT Resume Parser.

This module provides:
    1. **Skill-based search** with semantic synonym expansion.
    2. **Candidate ranking** by the number of matched skills.
    3. **Job description (JD) matching** that extracts keywords from a JD
       text and scores candidates by overlap with their skills.
"""

import os
import re

import pandas as pd

from utils.helpers import read_json, safe_split_skills


# ===========================================================================
# Default paths
# ===========================================================================
_SYNONYMS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "skills_synonyms.json")


# ===========================================================================
# Skill normalisation & synonym expansion
# ===========================================================================

def normalize_skill_query(skill: str) -> str:
    """
    Normalise a skill query string for case-insensitive comparison.

    Args:
        skill: Raw skill string (e.g. "  Machine Learning  ").

    Returns:
        Lowercased, stripped string.
    """
    return skill.strip().lower()


def semantic_skill_expand(skill: str, synonyms_dict: dict[str, list[str]]) -> list[str]:
    """
    Expand a skill query using a synonym dictionary.

    If the query matches a key in the synonyms dict, all associated
    synonyms are included.  The original skill is always included.

    Args:
        skill: Normalised skill string.
        synonyms_dict: Mapping from canonical skill → list of synonyms.

    Returns:
        Expanded list of skill strings (all lowercase).
    """
    skill = normalize_skill_query(skill)
    expanded = {skill}

    for key, synonyms in synonyms_dict.items():
        key_lower = key.lower()
        synonyms_lower = [s.lower() for s in synonyms]

        # If the query matches the key or any synonym, include all
        if skill == key_lower or skill in synonyms_lower:
            expanded.add(key_lower)
            expanded.update(synonyms_lower)

    return sorted(expanded)


def load_synonyms(path: str | None = None) -> dict[str, list[str]]:
    """
    Load the skills synonym dictionary from JSON.

    Args:
        path: Optional custom path.  Falls back to ``data/skills_synonyms.json``.

    Returns:
        Synonym dictionary.
    """
    path = path or _SYNONYMS_PATH
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


# ===========================================================================
# Candidate filtering
# ===========================================================================

def filter_candidates_by_skill(df: pd.DataFrame, query_skill: str) -> pd.DataFrame:
    """
    Filter a candidate DataFrame to rows whose Skills column contains
    the query skill (case-insensitive, with semantic expansion).

    Args:
        df: DataFrame with a "Skills" column (comma-separated strings).
        query_skill: Skill to search for.

    Returns:
        Filtered DataFrame.
    """
    if df.empty or "Skills" not in df.columns:
        return pd.DataFrame()

    synonyms_dict = load_synonyms()
    expanded = semantic_skill_expand(query_skill, synonyms_dict)

    def _has_skill(row_skills: str) -> bool:
        candidate_skills = [s.lower().strip() for s in str(row_skills).split(",")]
        return any(
            any(exp_skill in cs for exp_skill in expanded)
            for cs in candidate_skills
        )

    mask = df["Skills"].apply(_has_skill)
    return df[mask].copy()


def rank_candidates_by_skill_match(
    df: pd.DataFrame, expanded_skills: list[str]
) -> pd.DataFrame:
    """
    Rank candidates by how many of the expanded skill set they match.

    Adds a ``MatchedSkillCount`` column and sorts descending.

    Args:
        df: Candidate DataFrame.
        expanded_skills: List of expanded skill strings (lowercase).

    Returns:
        DataFrame sorted by MatchedSkillCount (descending).
    """
    if df.empty or "Skills" not in df.columns:
        return pd.DataFrame()

    def _count_matches(row_skills: str) -> int:
        candidate_skills = [s.lower().strip() for s in str(row_skills).split(",")]
        return sum(
            1 for exp in expanded_skills
            if any(exp in cs for cs in candidate_skills)
        )

    result = df.copy()
    result["MatchedSkillCount"] = result["Skills"].apply(_count_matches)
    return result.sort_values("MatchedSkillCount", ascending=False)


# ===========================================================================
# Job Description matching
# ===========================================================================

def calculate_jd_match_score(candidate_skills: list[str], jd_text: str) -> float:
    """
    Compute a percentage overlap between candidate skills and a job
    description's extracted keywords.

    Algorithm:
        1. Tokenise and clean the JD text.
        2. Build a set of JD keywords (lowercased).
        3. For each candidate skill, check if it appears in the JD text.
        4. Score = (matched_skills / total_candidate_skills) * 100.

    Args:
        candidate_skills: List of candidate skill strings.
        jd_text: Raw job description text.

    Returns:
        Match score as a percentage (0.0–100.0).
    """
    if not candidate_skills or not jd_text:
        return 0.0

    jd_lower = jd_text.lower()
    matched = sum(
        1 for skill in candidate_skills
        if skill.lower().strip() in jd_lower
    )

    return round((matched / len(candidate_skills)) * 100, 2)


def shortlist_by_job_description(
    df: pd.DataFrame, jd_text: str
) -> pd.DataFrame:
    """
    Score and rank all candidates against a job description.

    Adds a ``JDMatchScore`` column and sorts descending.

    Args:
        df: Candidate DataFrame with "Skills" column.
        jd_text: Raw job description text.

    Returns:
        DataFrame with JDMatchScore, sorted best-first.
    """
    if df.empty or "Skills" not in df.columns:
        return pd.DataFrame()

    def _jd_score(row_skills: str) -> float:
        skills = safe_split_skills(row_skills)
        return calculate_jd_match_score(skills, jd_text)

    result = df.copy()
    result["JDMatchScore"] = result["Skills"].apply(_jd_score)
    return result.sort_values("JDMatchScore", ascending=False)
