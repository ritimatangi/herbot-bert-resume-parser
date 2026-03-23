"""
evaluate.py – NER Model Evaluation Script for HerBOT Resume Parser.

Improvement over v1:
    - Clearly separates misleading overall accuracy from entity-only metrics.
    - Shows O-vs-entity prediction distribution to diagnose underprediction.
    - Reports per-label support and prediction counts.
    - Explains WHY high accuracy can coexist with zero entity recall.

Usage:
    python evaluate.py

Data loading priority:
    1. data/test_data.json   (held-out test set from prepare_data.py)
    2. data/val_data.json    (validation fallback)
    3. data/sample_annotated_data.json auto-split (legacy)
"""

import json
import os
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast, BertForTokenClassification
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split


# ===========================================================================
# Configuration (must match train.py)
# ===========================================================================
MODEL_DIR = "models/"
TEST_DATA_PATH = "data/test_data.json"
VAL_DATA_PATH = "data/val_data.json"
FALLBACK_DATA_PATH = "data/sample_annotated_data.json"
MAX_LEN = 256
BATCH_SIZE = 16
SEED = 42
VALIDATION_SPLIT = 0.2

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

label2id = {label: idx for idx, label in enumerate(ENTITY_LABELS)}
id2label = {idx: label for idx, label in enumerate(ENTITY_LABELS)}


# ===========================================================================
# Dataset (same alignment logic as train.py)
# ===========================================================================

class NERDataset(Dataset):
    """Minimal NER dataset for evaluation."""

    def __init__(self, examples, tokenizer, max_len):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        tokens = example["tokens"]
        ner_tags = example["ner_tags"]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )

        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            elif word_id != previous_word_id:
                label_str = ner_tags[word_id] if word_id < len(ner_tags) else "O"
                aligned_labels.append(label2id.get(label_str, 0))
            else:
                aligned_labels.append(-100)
            previous_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


# ===========================================================================
# Data loading
# ===========================================================================

def load_eval_data() -> tuple[list[dict], str]:
    """Load evaluation data with priority: test > val > fallback auto-split."""
    if os.path.isfile(TEST_DATA_PATH):
        with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f), f"test set ({TEST_DATA_PATH})"

    if os.path.isfile(VAL_DATA_PATH):
        with open(VAL_DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f), f"validation set ({VAL_DATA_PATH})"

    if os.path.isfile(FALLBACK_DATA_PATH):
        with open(FALLBACK_DATA_PATH, "r", encoding="utf-8") as f:
            all_examples = json.load(f)
        if len(all_examples) < 3:
            return all_examples, f"full dataset ({FALLBACK_DATA_PATH})"
        _, val_examples = train_test_split(
            all_examples, test_size=VALIDATION_SPLIT, random_state=SEED
        )
        return val_examples, f"auto-split val ({FALLBACK_DATA_PATH})"

    return [], "no data found"


# ===========================================================================
# Evaluation
# ===========================================================================

def evaluate():
    """Run evaluation with entity-focused metrics."""

    # --- Check model exists ---
    if not os.path.isdir(MODEL_DIR):
        print(
            f"[ERROR] Model directory '{MODEL_DIR}' not found.\n"
            "Please run train.py first."
        )
        return

    # --- Load data ---
    eval_examples, source = load_eval_data()
    if not eval_examples:
        print("[ERROR] No evaluation data found.")
        return

    print(f"[INFO] Evaluating on {len(eval_examples)} examples from {source}.")

    # --- Load model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
    model = BertForTokenClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    # --- DataLoader ---
    eval_dataset = NERDataset(eval_examples, tokenizer, MAX_LEN)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- Predict ---
    all_true_labels = []
    all_pred_labels = []

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)

            for i in range(labels.size(0)):
                for j in range(labels.size(1)):
                    true_label_id = labels[i][j].item()
                    if true_label_id == -100:
                        continue
                    pred_label_id = predictions[i][j].item()
                    all_true_labels.append(id2label.get(true_label_id, "O"))
                    all_pred_labels.append(id2label.get(pred_label_id, "O"))

    if not all_true_labels:
        print("[WARNING] No valid tokens to evaluate.")
        return

    # =====================================================================
    # METRICS REPORT
    # =====================================================================
    print(f"\n{'='*65}")
    print("  NER Model Evaluation Results")
    print(f"{'='*65}\n")

    # --- 1. Overall token accuracy (WITH warning about misleading metric) ---
    acc = accuracy_score(all_true_labels, all_pred_labels)
    print(f"  Overall Token Accuracy: {acc:.4f}")
    print(f"  ⚠ WARNING: This metric is MISLEADING for NER because O tokens")
    print(f"  dominate the dataset. A model predicting all-O achieves ~90%.")
    print()

    # --- 2. O vs Entity prediction distribution ---
    true_counts = Counter(all_true_labels)
    pred_counts = Counter(all_pred_labels)

    true_entity = sum(v for k, v in true_counts.items() if k != "O")
    pred_entity = sum(v for k, v in pred_counts.items() if k != "O")
    total_tokens = len(all_true_labels)

    print(f"  Prediction distribution:")
    print(f"    Total evaluated tokens : {total_tokens}")
    print(f"    True O tokens          : {true_counts['O']}  ({100*true_counts['O']/total_tokens:.1f}%)")
    print(f"    True entity tokens     : {true_entity}  ({100*true_entity/total_tokens:.1f}%)")
    print(f"    Predicted O tokens     : {pred_counts.get('O', 0)}")
    print(f"    Predicted entity tokens: {pred_entity}")
    print()

    if pred_entity == 0:
        print("  ❌ MODEL IS PREDICTING ZERO ENTITIES — all predictions are O!")
        print("     This means the model has not learned entity patterns.")
        print("     Root cause: unweighted loss + O-label dominance.")
        print("     Fix: use class-weighted loss in train.py (already applied in v2).")
        print()

    # --- 3. Per-label support and prediction counts ---
    present_labels = sorted(set(all_true_labels) | set(all_pred_labels))
    entity_labels = [l for l in present_labels if l != "O"]

    print(f"  Per-label token counts (true vs predicted):")
    print(f"    {'Label':20s} {'True':>8s} {'Pred':>8s}")
    print(f"    {'-'*20} {'-'*8} {'-'*8}")
    for label in present_labels:
        t = true_counts.get(label, 0)
        p = pred_counts.get(label, 0)
        marker = " ← underpredicted" if t > 0 and p == 0 else ""
        print(f"    {label:20s} {t:8d} {p:8d}{marker}")
    print()

    # --- 4. Entity-only classification report (THE IMPORTANT METRIC) ---
    if entity_labels:
        print(f"  {'='*60}")
        print(f"  ENTITY-ONLY Report (excluding O) — THIS IS WHAT MATTERS")
        print(f"  {'='*60}\n")

        print(classification_report(
            all_true_labels,
            all_pred_labels,
            labels=entity_labels,
            target_names=entity_labels,
            zero_division=0,
        ))

        # Compute micro-averaged entity F1
        entity_true_filtered = []
        entity_pred_filtered = []
        for t, p in zip(all_true_labels, all_pred_labels):
            if t != "O" or p != "O":
                entity_true_filtered.append(t)
                entity_pred_filtered.append(p)

        if entity_true_filtered:
            entity_correct = sum(1 for t, p in zip(entity_true_filtered, entity_pred_filtered) if t == p)
            entity_micro_acc = entity_correct / len(entity_true_filtered)
            print(f"  Entity micro accuracy: {entity_micro_acc:.4f}")
            print(f"  (This counts correct predictions ONLY among entity-involved tokens)\n")

    # --- 5. Full classification report (for completeness) ---
    print(f"  {'='*60}")
    print(f"  Full Classification Report (all labels including O)")
    print(f"  {'='*60}\n")

    print(classification_report(
        all_true_labels,
        all_pred_labels,
        labels=present_labels,
        target_names=present_labels,
        zero_division=0,
    ))

    print(f"{'='*65}")
    print("  Evaluation complete.")
    print(f"{'='*65}")


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    evaluate()
