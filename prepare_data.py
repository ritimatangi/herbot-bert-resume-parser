"""
prepare_data.py – Dataset Preparation for HerBOT Resume Parser.

Converts the DataTurks 'Resume Entities for NER' Kaggle dataset from
character-offset span annotations into token-level BIO format suitable
for BERT token classification.

Key improvements (v2):
    - Validates annotation text against source text at the given offsets.
    - Falls back to string search if offsets are misaligned (common in
      crowd-sourced annotation data).
    - Filters out examples with zero entity tokens (O-only).
    - Reports detailed label distribution stats per split.
    - Shows O-vs-entity ratio to diagnose class imbalance.

Dataset source:
    https://www.kaggle.com/datasets/dataturks/resume-entities-for-ner

Expected input file:
    data/Entity Recognition in Resumes.json   (JSON Lines format)

Output files:
    data/train_data.json   (~70%)
    data/val_data.json     (~15%)
    data/test_data.json    (~15%)

Usage:
    python prepare_data.py
"""

import json
import os
import re
import random
from collections import Counter

from sklearn.model_selection import train_test_split


# ===========================================================================
# Configuration
# ===========================================================================
SEED = 42
RAW_DATA_PATH = "data/Entity Recognition in Resumes.json"
TRAIN_OUT = "data/train_data.json"
VAL_OUT = "data/val_data.json"
TEST_OUT = "data/test_data.json"
COMBINED_OUT = "data/sample_annotated_data.json"  # backward compat

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(SEED)


# ===========================================================================
# Label mapping: DataTurks entity labels → HerBOT BIO labels
# ===========================================================================
LABEL_MAP = {
    "Name":                   "NAME",
    "Email Address":          "EMAIL",
    "Skills":                 "SKILL",
    "Degree":                 "DEGREE",
    "College Name":           "DEGREE",
    "Designation":            "EXPERIENCE",
    "Years of Experience":    "EXPERIENCE",
    "Companies worked at":    "COMPANY",
    "Graduation Year":        "DEGREE",
    "Location":               None,           # not in our schema
    "UNKNOWN":                None,
}


# ===========================================================================
# Core conversion logic
# ===========================================================================

def load_dataturks_file(path: str) -> list[dict]:
    """
    Load the DataTurks JSON Lines file.

    Each line is a separate JSON object. Malformed lines are skipped.
    """
    entries = []
    skipped = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            if not isinstance(obj, dict):
                skipped += 1
                continue
            if "content" not in obj or not obj["content"]:
                skipped += 1
                continue
            if "annotation" not in obj or obj["annotation"] is None:
                skipped += 1
                continue

            entries.append(obj)

    print(f"[INFO] Loaded {len(entries)} entries from '{path}' (skipped {skipped} malformed)")
    return entries


def _fix_offset(text: str, ann_text: str, start: int, end: int) -> tuple[int, int] | None:
    """
    Try to correct misaligned offsets.

    DataTurks annotations sometimes have slightly wrong character offsets.
    This function checks whether the annotation text matches the source text
    at the declared offset; if not, it searches for the annotation text
    nearby (within ±50 chars) or globally.

    Returns:
        Corrected (start, end_inclusive) tuple, or None if unfixable.
    """
    ann_text_clean = ann_text.strip()
    if not ann_text_clean:
        return None

    # Check if offset already matches
    extracted = text[start:end + 1].strip()
    if extracted == ann_text_clean:
        return (start, end)

    # Search nearby first (±50 chars)
    search_start = max(0, start - 50)
    search_end = min(len(text), end + 50)
    region = text[search_start:search_end]
    idx = region.find(ann_text_clean)
    if idx >= 0:
        new_start = search_start + idx
        new_end = new_start + len(ann_text_clean) - 1
        return (new_start, new_end)

    # Global search as last resort
    idx = text.find(ann_text_clean)
    if idx >= 0:
        new_start = idx
        new_end = idx + len(ann_text_clean) - 1
        return (new_start, new_end)

    return None


def convert_entry_to_bio(entry: dict) -> dict | None:
    """
    Convert a single DataTurks entry from character-offset annotations
    to whitespace-tokenized BIO format.

    Algorithm:
        1. Split resume text by whitespace into tokens with char offsets.
        2. For each annotation span:
           a. Validate the annotation text against the source text.
           b. Fix misaligned offsets if needed.
           c. Find overlapping tokens.
           d. Assign B- tag to the first token, I- to the rest.
        3. Tokens with no annotation get O.
    """
    text = entry["content"]
    annotations = entry.get("annotation", [])

    if not text or not isinstance(text, str):
        return None

    # Step 1: Whitespace tokenization with character offsets
    tokens = []
    token_offsets = []  # list of (start, end_exclusive) char positions

    for match in re.finditer(r"\S+", text):
        tokens.append(match.group())
        token_offsets.append((match.start(), match.end()))

    if not tokens:
        return None

    # Initialize all tags as 'O'
    ner_tags = ["O"] * len(tokens)

    # Track conversion stats
    annotations_mapped = 0
    annotations_skipped = 0

    # Step 2: Process each annotation span
    for ann in annotations:
        if not isinstance(ann, dict):
            continue

        # Extract label
        label_list = ann.get("label", [])
        if not label_list or not isinstance(label_list, list):
            continue
        raw_label = label_list[0]

        # Map to HerBOT label
        herbot_label = LABEL_MAP.get(raw_label)
        if herbot_label is None:
            continue  # skip labels not in our schema (e.g., Location)

        # Extract span offsets and annotation text
        points = ann.get("points", [])
        if not points or not isinstance(points, list):
            continue
        point = points[0]
        if not isinstance(point, dict):
            continue

        span_start = point.get("start", -1)
        span_end = point.get("end", -1)
        ann_text = point.get("text", "")

        if span_start < 0 or span_end < 0:
            continue

        # Validate and fix offsets using annotation text
        if ann_text:
            fixed = _fix_offset(text, ann_text, span_start, span_end)
            if fixed is not None:
                span_start, span_end = fixed
            # If we can't fix and text doesn't match, still try original offsets

        # DataTurks 'end' is inclusive — make exclusive
        span_end_exclusive = span_end + 1

        # Step 3: Find overlapping tokens
        first_token_found = False
        for tok_idx, (tok_start, tok_end) in enumerate(token_offsets):
            # Token overlaps span if: tok_start < span_end AND tok_end > span_start
            if tok_start < span_end_exclusive and tok_end > span_start:
                if not first_token_found:
                    ner_tags[tok_idx] = f"B-{herbot_label}"
                    first_token_found = True
                else:
                    ner_tags[tok_idx] = f"I-{herbot_label}"

        if first_token_found:
            annotations_mapped += 1
        else:
            annotations_skipped += 1

    return {
        "tokens": tokens,
        "ner_tags": ner_tags,
        "_mapped": annotations_mapped,
        "_skipped": annotations_skipped,
    }


def convert_all(entries: list[dict]) -> list[dict]:
    """
    Convert all DataTurks entries to BIO format.

    Filters out examples that have ZERO entity tokens (all O), since
    these don't help the model learn entity patterns and worsen class
    imbalance.
    """
    converted = []
    all_o_count = 0
    failed = 0
    total_mapped = 0
    total_skipped = 0

    for entry in entries:
        result = convert_entry_to_bio(entry)
        if result is None:
            failed += 1
            continue

        # Sanity check
        if len(result["tokens"]) != len(result["ner_tags"]):
            failed += 1
            continue

        total_mapped += result.pop("_mapped")
        total_skipped += result.pop("_skipped")

        # Filter out examples with zero entity tokens
        has_entities = any(tag != "O" for tag in result["ner_tags"])
        if not has_entities:
            all_o_count += 1
            continue

        converted.append(result)

    print(f"[INFO] Conversion results:")
    print(f"  Successfully converted : {len(converted)} examples")
    print(f"  All-O (no entities)    : {all_o_count} (filtered out)")
    print(f"  Failed to convert      : {failed}")
    print(f"  Annotations mapped     : {total_mapped}")
    print(f"  Annotations skipped    : {total_skipped}")

    return converted


# ===========================================================================
# Split and save
# ===========================================================================

def split_and_save(examples: list[dict]) -> None:
    """Split examples into train/val/test and save to JSON files."""

    train_data, temp_data = train_test_split(
        examples,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=SEED,
    )

    relative_test_ratio = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_data, test_data = train_test_split(
        temp_data,
        test_size=relative_test_ratio,
        random_state=SEED,
    )

    print(f"\n[INFO] Split summary:")
    print(f"  Train : {len(train_data)} examples")
    print(f"  Val   : {len(val_data)} examples")
    print(f"  Test  : {len(test_data)} examples")

    # Show per-split entity stats
    for name, data in [("Train", train_data), ("Val", val_data), ("Test", test_data)]:
        _print_entity_stats(data, name)

    # Show overall class imbalance
    _print_class_balance(examples)

    # Save files
    _save_json(TRAIN_OUT, train_data)
    _save_json(VAL_OUT, val_data)
    _save_json(TEST_OUT, test_data)
    _save_json(COMBINED_OUT, examples)

    print(f"\n[SUCCESS] Data files saved:")
    print(f"  {TRAIN_OUT}")
    print(f"  {VAL_OUT}")
    print(f"  {TEST_OUT}")
    print(f"  {COMBINED_OUT} (combined, backward compatible)")


def _save_json(path: str, data: list) -> None:
    """Save data list to JSON file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _print_entity_stats(examples: list[dict], split_name: str) -> None:
    """Print entity type distribution for a split."""
    b_counts: Counter = Counter()
    total_tokens = 0

    for ex in examples:
        total_tokens += len(ex["ner_tags"])
        for tag in ex["ner_tags"]:
            if tag.startswith("B-"):
                b_counts[tag[2:]] += 1

    print(f"\n  [{split_name}] Entity mentions (B- counts) across {total_tokens} tokens:")
    for etype, count in sorted(b_counts.items(), key=lambda x: -x[1]):
        print(f"    {etype:15s}: {count}")


def _print_class_balance(examples: list[dict]) -> None:
    """Print O vs entity token ratio — critical for understanding imbalance."""
    tag_counts: Counter = Counter()

    for ex in examples:
        for tag in ex["ner_tags"]:
            tag_counts[tag] += 1

    total = sum(tag_counts.values())
    o_count = tag_counts.get("O", 0)
    entity_count = total - o_count

    print(f"\n[INFO] Class balance (all data):")
    print(f"  Total tokens  : {total}")
    print(f"  O tokens      : {o_count} ({100 * o_count / total:.1f}%)")
    print(f"  Entity tokens : {entity_count} ({100 * entity_count / total:.1f}%)")
    print(f"  Imbalance ratio: {o_count / max(entity_count, 1):.1f}x")
    print()
    print(f"  Per-label token counts:")
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        pct = 100 * count / total
        print(f"    {tag:20s}: {count:6d}  ({pct:5.2f}%)")


# ===========================================================================
# Main
# ===========================================================================

def main():
    """Main entry point."""
    print("=" * 60)
    print("  HerBOT – Dataset Preparation (v2)")
    print("  Converting DataTurks → BIO token format")
    print("=" * 60)
    print()

    if not os.path.isfile(RAW_DATA_PATH):
        print(f"[ERROR] Raw dataset not found at '{RAW_DATA_PATH}'.")
        print()
        print("Please download the dataset from Kaggle:")
        print("  https://www.kaggle.com/datasets/dataturks/resume-entities-for-ner")
        print()
        print("Then place the file as:")
        print(f"  {RAW_DATA_PATH}")
        return

    entries = load_dataturks_file(RAW_DATA_PATH)
    if not entries:
        print("[ERROR] No valid entries found.")
        return

    examples = convert_all(entries)
    if len(examples) < 5:
        print("[ERROR] Too few examples converted. Check the dataset file format.")
        return

    split_and_save(examples)

    print()
    print("[NEXT STEPS]")
    print("  1. Train the model:  python train.py")
    print("  2. Evaluate:         python evaluate.py")
    print("  3. Run the app:      streamlit run app.py")


if __name__ == "__main__":
    main()
