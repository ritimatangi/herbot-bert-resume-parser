"""
ner_model.py – BERT-Based Named Entity Recognition for HerBOT Resume Parser.

This module wraps a fine-tuned BERT token-classification model for extracting
resume entities such as NAME, EMAIL, SKILL, DEGREE, COMPANY, EXPERIENCE,
and PROJECT.

Workflow:
    1. Load the saved model + tokenizer from models/ directory.
    2. Tokenize input text, run inference, decode predictions.
    3. Align sub-word tokens back to word-level labels (first sub-word only).
    4. Group B-/I- prefixed labels into entity spans.
    5. Post-process each field with heuristics to filter noise.
    6. Return a structured dictionary of deduplicated entities.

Key fix (v2): predict_tokens() now uses word_ids() for sub-word alignment,
matching the same logic used in train.py.  This prevents sub-word fragments
from being emitted as separate tokens and avoids garbage entity spans.
"""

from __future__ import annotations

import os
import re
import json
import string

import torch
from transformers import BertTokenizerFast, BertForTokenClassification

from utils.preprocess import extract_email_regex
from utils.helpers import clean_list


# ===========================================================================
# Entity label scheme
# ===========================================================================
ENTITY_LABELS = [
    "O",
    "B-NAME", "I-NAME",
    "B-EMAIL", "I-EMAIL",
    "B-SKILL", "I-SKILL",
    "B-DEGREE", "I-DEGREE",
    "B-COMPANY", "I-COMPANY",
    "B-EXPERIENCE", "I-EXPERIENCE",
    "B-PROJECT", "I-PROJECT",
]

# Punctuation set used to skip punctuation-only tokens
_PUNCT_CHARS = set(string.punctuation)

# Maximum number of tokens allowed in a single B-/I- entity span.
# Prevents runaway I- chains from producing giant garbage strings.
_MAX_SPAN_TOKENS = 15

# Known academic keywords used by _clean_degree()
_DEGREE_KEYWORDS = {
    "b.tech", "btech", "b.sc", "bsc", "b.e.", "be", "b.a.", "ba",
    "b.com", "bcom", "bachelor", "diploma", "associate", "certificate",
    "m.tech", "mtech", "m.s.", "ms", "mba", "m.sc", "msc", "m.e.",
    "m.a.", "ma", "master", "phd", "ph.d", "doctorate", "doctoral",
    "computer", "science", "engineering", "information", "technology",
    "electronics", "data", "artificial", "intelligence", "statistics",
    "it", "cse", "ece", "eee", "mca", "bca",
}


class ResumeNER:
    """
    BERT-based Named Entity Recognition model for resume text.

    Usage::

        ner = ResumeNER(model_dir="models/")
        ner.load_model()
        entities = ner.extract_entities("Riti Matangi is skilled in Python ...")
    """

    def __init__(self, model_dir: str = "models/"):
        """
        Initialise the NER wrapper.

        Args:
            model_dir: Directory containing the saved BERT model, tokenizer,
                       and label_map.json.
        """
        self.model_dir = model_dir
        self.model = None
        self.tokenizer = None
        self.id2label: dict[int, str] = {}
        self.label2id: dict[str, int] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """
        Load the fine-tuned model, tokenizer, and label maps from disk.

        Raises:
            FileNotFoundError: If model directory or required files are missing.
        """
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(
                f"Model directory '{self.model_dir}' not found. "
                "Please run train.py first to fine-tune and save the model."
            )

        label_map_path = os.path.join(self.model_dir, "label_map.json")
        if not os.path.isfile(label_map_path):
            raise FileNotFoundError(
                f"Label map not found at '{label_map_path}'. "
                "Please run train.py to generate it."
            )

        # Load label maps
        with open(label_map_path, "r", encoding="utf-8") as f:
            label_data = json.load(f)
        self.id2label = {int(k): v for k, v in label_data["id2label"].items()}
        self.label2id = label_data["label2id"]

        # Load tokenizer and model
        self.tokenizer = BertTokenizerFast.from_pretrained(self.model_dir)
        self.model = BertForTokenClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    # Prediction (FIXED sub-word alignment)
    # ------------------------------------------------------------------

    def predict_tokens(self, text: str) -> list[tuple[str, str]]:
        """
        Tokenize text, run the model, and return aligned (word, label) pairs.

        Sub-word alignment strategy (mirrors train.py):
            - Only the FIRST sub-word of each original word gets a label.
            - Continuation sub-words (same word_id as previous) are skipped.
            - Special tokens (word_id == None) are skipped.

        This prevents sub-word fragments like '##ing' or '##.com' from
        appearing as separate entity tokens and generating garbage spans.

        Args:
            text: Input text (lightly preprocessed).

        Returns:
            List of (word, entity_label) tuples — one per original word.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Split text into whitespace-delimited words so we can reconstruct
        # the original word for each prediction.
        words = text.split()

        # Tokenise using is_split_into_words=True, the same way train.py does.
        # This ensures word_ids() correctly maps sub-words to original words.
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # (1, seq_len, num_labels)

        predictions = torch.argmax(logits, dim=-1)[0].cpu().tolist()

        # Use word_ids() for alignment — exactly as train.py does for labels
        word_ids = encoding.word_ids(batch_index=0)

        word_label_pairs: list[tuple[str, str]] = []
        previous_word_id = None

        for token_idx, word_id in enumerate(word_ids):
            if word_id is None:
                # Special token ([CLS], [SEP], [PAD]) — skip
                previous_word_id = word_id
                continue

            if word_id == previous_word_id:
                # Continuation sub-word of the same word — skip
                previous_word_id = word_id
                continue

            # First sub-word of a new word — emit the full original word
            pred_id = predictions[token_idx]
            label = self.id2label.get(pred_id, "O")
            original_word = words[word_id] if word_id < len(words) else ""

            if original_word.strip():
                word_label_pairs.append((original_word, label))

            previous_word_id = word_id

        return word_label_pairs

    # ------------------------------------------------------------------
    # Entity extraction
    # ------------------------------------------------------------------

    def extract_entities(self, text: str) -> dict:
        """
        Run NER on text and return a structured entity dictionary.

        Steps:
            1. Predict token-level labels with correct sub-word alignment.
            2. Group consecutive B-/I- spans into entity strings.
            3. Post-process each field with heuristics.
            4. Fall back to regex for email if BERT missed it.

        Args:
            text: Resume text (lightly preprocessed).

        Returns:
            Dictionary with keys: name, email, skills, degree, company,
            experience, projects.
        """
        token_label_pairs = self.predict_tokens(text)
        raw_entities = self.group_entities(token_label_pairs)
        structured = self.normalize_entities(raw_entities, raw_text=text)

        # Regex fallback for email
        if not structured.get("email"):
            structured["email"] = extract_email_regex(text)

        return structured

    # ------------------------------------------------------------------
    # Entity grouping (IMPROVED with guards)
    # ------------------------------------------------------------------

    @staticmethod
    def group_entities(tokens_labels: list[tuple[str, str]]) -> dict[str, list[str]]:
        """
        Merge consecutive B-/I- tagged tokens into entity strings.

        Improvements over v1:
            - Punctuation-only tokens are skipped before grouping.
            - A max span length prevents runaway I- chains from producing
              giant garbage strings.

        Example:
            [("Riti", "B-NAME"), ("Matangi", "I-NAME"), ("knows", "O")]
            -> {"NAME": ["Riti Matangi"]}

        Args:
            tokens_labels: List of (token, label) pairs.

        Returns:
            Dict mapping entity type to list of entity strings.
        """
        entities: dict[str, list[str]] = {}
        current_entity_type: str | None = None
        current_tokens: list[str] = []

        def _flush():
            """Save the current entity span if non-empty."""
            if current_entity_type and current_tokens:
                span = " ".join(current_tokens).strip()
                if span:
                    entities.setdefault(current_entity_type, []).append(span)

        for token, label in tokens_labels:
            # Skip punctuation-only tokens — they should not start or
            # continue an entity span.
            if all(ch in _PUNCT_CHARS for ch in token):
                # Flush any open span because punctuation breaks continuity
                _flush()
                current_entity_type = None
                current_tokens = []
                continue

            if label.startswith("B-"):
                _flush()
                current_entity_type = label[2:]
                current_tokens = [token]

            elif label.startswith("I-"):
                tag_type = label[2:]
                if tag_type == current_entity_type and len(current_tokens) < _MAX_SPAN_TOKENS:
                    current_tokens.append(token)
                else:
                    # Mismatched I- tag or span too long — flush and start fresh
                    _flush()
                    current_entity_type = tag_type
                    current_tokens = [token]

            else:
                # O label — flush current entity
                _flush()
                current_entity_type = None
                current_tokens = []

        # Flush the last entity
        _flush()

        return entities

    # ------------------------------------------------------------------
    # Post-processing and normalisation (NEW heuristics)
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_entities(entity_dict: dict[str, list[str]], raw_text: str = "") -> dict:
        """
        Convert raw grouped entities into the final structured output format.

        Applies field-specific heuristics to filter noisy predictions from
        a small training set. Each field has a dedicated cleaner.

        Args:
            entity_dict: Output from group_entities().
            raw_text: Original text used for regex fallbacks.

        Returns:
            Normalised dictionary with clean, deduplicated entities.
        """
        return {
            "name": _clean_name(entity_dict.get("NAME", [])),
            "email": _clean_email(entity_dict.get("EMAIL", []), raw_text),
            "skills": _clean_skills(entity_dict.get("SKILL", [])),
            "degree": _clean_degrees(entity_dict.get("DEGREE", [])),
            "company": _clean_companies(entity_dict.get("COMPANY", [])),
            "experience": _clean_experience(entity_dict.get("EXPERIENCE", [])),
            "projects": _clean_projects(entity_dict.get("PROJECT", [])),
        }


# ======================================================================
# Field-specific post-processing heuristics
# ======================================================================

def _clean_name(name_spans: list[str]) -> str:
    """
    Return the best candidate name.

    Rules:
        - Must be ≤5 words.
        - Must contain only letters, spaces, hyphens, and periods.
        - Discard spans that contain digits.
        - Title-case the result.
        - Return the first valid span (most likely the actual name).
    """
    for span in name_spans:
        span = span.strip()
        words = span.split()
        if len(words) > 5:
            continue
        if re.search(r"\d", span):
            continue
        # Allow letters, spaces, hyphens, periods, apostrophes
        if not re.match(r"^[a-zA-Z\s.\-']+$", span):
            continue
        return span.title()
    return ""


def _clean_email(email_spans: list[str], raw_text: str) -> str:
    """
    Return a valid email address.

    Tries BERT-predicted spans first, then falls back to regex on raw text.
    """
    email_re = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
    for span in email_spans:
        match = email_re.search(span)
        if match:
            return match.group(0)
    # Regex fallback on full text
    return extract_email_regex(raw_text)


def _clean_skills(skill_spans: list[str]) -> list[str]:
    """
    Clean and deduplicate skills.

    Rules:
        - Each skill ≤5 words.
        - Strip leading/trailing punctuation.
        - Discard empty or overly long spans.
        - Deduplicate case-insensitively.
    """
    result: list[str] = []
    seen: set[str] = set()

    for span in skill_spans:
        span = span.strip().strip(string.punctuation).strip()
        if not span or len(span.split()) > 5:
            continue
        key = span.lower()
        if key not in seen:
            seen.add(key)
            result.append(span)
    return result


def _clean_degrees(degree_spans: list[str]) -> list[str]:
    """
    Filter degree spans to those containing known academic keywords.

    This prevents random text chunks from appearing as degrees.
    """
    result: list[str] = []
    seen: set[str] = set()

    for span in degree_spans:
        span = span.strip().strip(string.punctuation).strip()
        if not span or len(span.split()) > 8:
            continue
        words_lower = {w.lower().rstrip(".") for w in span.split()}
        # At least one word must be a known academic keyword
        if words_lower & _DEGREE_KEYWORDS:
            key = span.lower()
            if key not in seen:
                seen.add(key)
                result.append(span)
    return result


def _clean_companies(company_spans: list[str]) -> list[str]:
    """
    Clean company names.

    Rules:
        - ≤6 words.
        - Must contain at least one letter.
        - No digit-only or punctuation-only spans.
        - Deduplicate.
    """
    result: list[str] = []
    seen: set[str] = set()

    for span in company_spans:
        span = span.strip().strip(string.punctuation).strip()
        if not span or len(span.split()) > 6:
            continue
        if not re.search(r"[a-zA-Z]", span):
            continue
        key = span.lower()
        if key not in seen:
            seen.add(key)
            result.append(span)
    return result


def _clean_experience(experience_spans: list[str]) -> list[str]:
    """
    Clean experience spans.

    Rules:
        - ≤15 words (prevent giant text dumps).
        - Must contain at least one letter.
        - Deduplicate.
    """
    result: list[str] = []
    seen: set[str] = set()

    for span in experience_spans:
        span = span.strip().strip(string.punctuation).strip()
        if not span or len(span.split()) > 15:
            continue
        if not re.search(r"[a-zA-Z]", span):
            continue
        key = span.lower()
        if key not in seen:
            seen.add(key)
            result.append(span)
    return result


def _clean_projects(project_spans: list[str]) -> list[str]:
    """
    Clean project names.

    Rules:
        - ≤10 words.
        - Must contain at least one letter.
        - Deduplicate.
    """
    result: list[str] = []
    seen: set[str] = set()

    for span in project_spans:
        span = span.strip().strip(string.punctuation).strip()
        if not span or len(span.split()) > 10:
            continue
        if not re.search(r"[a-zA-Z]", span):
            continue
        key = span.lower()
        if key not in seen:
            seen.add(key)
            result.append(span)
    return result
