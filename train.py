"""
train.py – BERT NER Fine-Tuning Script for HerBOT Resume Parser.

Key improvement (v2):
    The original train.py used HuggingFace's built-in unweighted CrossEntropy
    via outputs.loss. Since >90% of tokens are O (non-entity), the model
    learned to predict O everywhere to minimize loss — achieving 89% accuracy
    while predicting almost zero entities.

    This version computes a CLASS-WEIGHTED loss that upweights entity labels
    based on inverse frequency, forcing the model to pay attention to the
    rare but important entity tokens.

Usage:
    python prepare_data.py   # first prepare data
    python train.py          # then train

Data loading priority:
    1. data/train_data.json + data/val_data.json  (prepared splits)
    2. data/sample_annotated_data.json            (fallback with auto-split)
"""

import json
import os
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizerFast,
    BertForTokenClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split


# ===========================================================================
# Reproducibility
# ===========================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ===========================================================================
# Hyperparameters
# ===========================================================================
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 8          # smaller batches = more gradient updates per epoch
LEARNING_RATE = 3e-5    # slightly higher for faster entity learning
EPOCHS = 10             # more epochs — 220 resumes need more passes
WARMUP_RATIO = 0.1
MODEL_DIR = "models/"

# Data paths
TRAIN_DATA_PATH = "data/train_data.json"
VAL_DATA_PATH = "data/val_data.json"
FALLBACK_DATA_PATH = "data/sample_annotated_data.json"
VALIDATION_SPLIT = 0.2

# Class weight cap — prevents extreme weights for very rare labels
MAX_CLASS_WEIGHT = 10.0


# ===========================================================================
# Entity label scheme (must match ner_model.py)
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

NUM_LABELS = len(ENTITY_LABELS)
label2id = {label: idx for idx, label in enumerate(ENTITY_LABELS)}
id2label = {idx: label for idx, label in enumerate(ENTITY_LABELS)}


# ===========================================================================
# Dataset
# ===========================================================================

class NERDataset(Dataset):
    """
    PyTorch Dataset for token-classified NER data.

    Each example has 'tokens' (list[str]) and 'ner_tags' (list[str]).
    Tokenises with BERT's fast tokenizer and aligns word-level labels
    to sub-word tokens using word_ids().
    """

    def __init__(self, examples: list[dict], tokenizer: BertTokenizerFast, max_len: int):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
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

        # Label alignment using word_ids()
        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)  # special tokens → ignored
            elif word_id != previous_word_id:
                # First sub-word of new word → assign the word's label
                label_str = ner_tags[word_id] if word_id < len(ner_tags) else "O"
                aligned_labels.append(label2id.get(label_str, 0))
            else:
                aligned_labels.append(-100)  # continuation sub-word → ignored
            previous_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


# ===========================================================================
# Class weight computation
# ===========================================================================

def compute_class_weights(train_examples: list[dict]) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from the training data.

    WHY THIS IS THE KEY FIX:
        In a typical resume, ~90%+ of tokens are O (non-entity).
        With unweighted loss, the model minimizes loss by predicting O
        for everything, achieving ~90% accuracy but 0% entity recall.

        Inverse-frequency weighting makes entity tokens worth MORE in the
        loss function, forcing the model to actually learn entity patterns.

    Formula:
        weight[class_i] = total_tokens / (num_classes * count[class_i])

    The weights are capped at MAX_CLASS_WEIGHT to avoid instability for
    very rare labels (like B-PROJECT which may have zero samples).

    Args:
        train_examples: Training data in BIO format.

    Returns:
        Tensor of shape (NUM_LABELS,) with class weights.
    """
    # Count token-level label frequencies
    counts = Counter()
    for ex in train_examples:
        for tag in ex["ner_tags"]:
            label_id = label2id.get(tag, 0)
            counts[label_id] += 1

    total = sum(counts.values())
    weights = torch.ones(NUM_LABELS, dtype=torch.float32)

    print(f"\n[INFO] Computing class weights (inverse frequency):")
    print(f"  Total tokens in training data: {total}")

    for label_id in range(NUM_LABELS):
        count = counts.get(label_id, 0)
        if count > 0:
            # Inverse frequency: rarer labels get higher weights
            w = total / (NUM_LABELS * count)
            weights[label_id] = min(w, MAX_CLASS_WEIGHT)
        else:
            # Labels with zero samples get max weight (will learn if seen)
            weights[label_id] = MAX_CLASS_WEIGHT

        label_name = id2label[label_id]
        print(f"    {label_name:20s}: count={count:6d}  weight={weights[label_id]:.3f}")

    return weights


# ===========================================================================
# Data loading
# ===========================================================================

def load_data() -> tuple[list[dict], list[dict]]:
    """
    Load training and validation data.

    Priority:
        1. Prepared splits (train_data.json + val_data.json)
        2. Fallback: sample_annotated_data.json with auto-split
    """
    if os.path.isfile(TRAIN_DATA_PATH) and os.path.isfile(VAL_DATA_PATH):
        print(f"[INFO] Loading prepared data splits...")
        with open(TRAIN_DATA_PATH, "r", encoding="utf-8") as f:
            train_examples = json.load(f)
        with open(VAL_DATA_PATH, "r", encoding="utf-8") as f:
            val_examples = json.load(f)
        print(f"[INFO] Train: {len(train_examples)}, Val: {len(val_examples)}")
        return train_examples, val_examples

    print(f"[INFO] Prepared splits not found. Falling back to '{FALLBACK_DATA_PATH}'...")
    if not os.path.isfile(FALLBACK_DATA_PATH):
        raise FileNotFoundError(
            f"No training data found.\n"
            f"  Option 1: Run 'python prepare_data.py' to prepare Kaggle data.\n"
            f"  Option 2: Ensure '{FALLBACK_DATA_PATH}' exists."
        )

    with open(FALLBACK_DATA_PATH, "r", encoding="utf-8") as f:
        all_examples = json.load(f)

    if len(all_examples) < 3:
        return all_examples, all_examples

    train_examples, val_examples = train_test_split(
        all_examples, test_size=VALIDATION_SPLIT, random_state=SEED
    )
    return train_examples, val_examples


# ===========================================================================
# Training loop
# ===========================================================================

def train():
    """Main training function with class-weighted loss."""

    # --- 1. Load data ---
    train_examples, val_examples = load_data()

    # --- 2. Compute class weights (THE KEY FIX) ---
    class_weights = compute_class_weights(train_examples)

    # --- 3. Tokenizer ---
    print(f"\n[INFO] Loading tokenizer: {MODEL_NAME}")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

    # --- 4. Datasets & DataLoaders ---
    train_dataset = NERDataset(train_examples, tokenizer, MAX_LEN)
    val_dataset = NERDataset(val_examples, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- 5. Model ---
    print(f"[INFO] Loading pre-trained model: {MODEL_NAME}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BertForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    # --- 6. Weighted loss function ---
    # Move class weights to device and create weighted CrossEntropyLoss.
    # ignore_index=-100 ensures special/padding tokens don't affect loss.
    class_weights = class_weights.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)

    # --- 7. Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # --- 8. Training with best-model checkpointing ---
    print(f"\n{'='*60}")
    print(f"  Starting training on {device}")
    print(f"  Epochs: {EPOCHS} | Batch size: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print(f"  Max seq length: {MAX_LEN} | Warmup steps: {warmup_steps}")
    print(f"  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    print(f"  Using class-weighted loss (entity labels upweighted)")
    print(f"{'='*60}\n")

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # ---- Training phase ----
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass — do NOT pass labels to model (we compute loss ourselves)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # (batch, seq_len, num_labels)

            # Compute WEIGHTED loss
            # Reshape: (batch * seq_len, num_labels) vs (batch * seq_len,)
            loss = loss_fn(logits.view(-1, NUM_LABELS), labels.view(-1))

            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if step % 5 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{EPOCHS} | "
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        avg_train_loss = total_loss / len(train_loader)

        # ---- Validation phase with entity prediction monitoring ----
        model.eval()
        val_loss = 0.0
        val_entity_true = 0   # true entity tokens (non-O)
        val_entity_pred = 0   # predicted entity tokens (non-O)
        val_entity_correct = 0  # correctly predicted entity tokens

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                batch_loss = loss_fn(logits.view(-1, NUM_LABELS), labels.view(-1))
                val_loss += batch_loss.item()

                # Count entity predictions for monitoring
                predictions = torch.argmax(logits, dim=-1)
                for i in range(labels.size(0)):
                    for j in range(labels.size(1)):
                        true_id = labels[i][j].item()
                        if true_id == -100:
                            continue
                        pred_id = predictions[i][j].item()
                        if true_id != 0:  # not O
                            val_entity_true += 1
                        if pred_id != 0:  # not O
                            val_entity_pred += 1
                        if true_id != 0 and pred_id == true_id:
                            val_entity_correct += 1

        avg_val_loss = val_loss / max(len(val_loader), 1)

        # Compute entity recall for monitoring
        entity_recall = val_entity_correct / max(val_entity_true, 1)

        # ---- Epoch summary ----
        improved = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            _save_model(model, tokenizer)
            improved = " ★ saved"

        print(
            f"\n  Epoch {epoch}: "
            f"Train Loss={avg_train_loss:.4f} | "
            f"Val Loss={avg_val_loss:.4f} | "
            f"Entity true={val_entity_true} pred={val_entity_pred} "
            f"recall={entity_recall:.3f}{improved}\n"
        )

    print(f"\n[SUCCESS] Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"[INFO] Model saved to '{MODEL_DIR}'")
    print("[INFO] Next: run 'python evaluate.py' or 'streamlit run app.py'")


def _save_model(model, tokenizer):
    """Save model, tokenizer, and label maps to MODEL_DIR."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    label_map = {"id2label": id2label, "label2id": label2id}
    label_map_path = os.path.join(MODEL_DIR, "label_map.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    train()
