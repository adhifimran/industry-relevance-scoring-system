from pathlib import Path
import json
import re
import inspect
import random

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


# =========================================================
# Config
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "final_merge_dataset.csv"

ARTIFACT_DIR = PROJECT_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "indobert_industry_model"

MODEL_NAME = "indobenchmark/indobert-base-p1"

RANDOM_SEED = 42
MAX_CONTENT_WORDS = 350
MAX_LENGTH = 256
MAX_SAMPLES_PER_CLASS = 1500
MIN_SAMPLES_PER_CLASS = 30

NUM_EPOCHS = 3
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
LEARNING_RATE = 2e-5


# =========================================================
# Reproducibility
# =========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"Using device: {device_name}")


# =========================================================
# Industry taxonomy for weak labeling
# =========================================================

INDUSTRY_TAXONOMY = {
    "agriculture_fisheries": [
        "pertanian", "perkebunan", "pangan", "beras", "jagung", "gula",
        "petani", "nelayan", "perikanan", "ikan", "udang", "sawit",
        "kelapa sawit", "pupuk", "komoditas pangan", "hortikultura"
    ],
    "banking_finance": [
        "bank", "perbankan", "kredit", "pinjaman", "ojk", "bi",
        "bank indonesia", "rupiah", "suku bunga", "inflasi", "investasi",
        "saham", "ihsg", "bursa", "obligasi", "asuransi", "fintech",
        "pajak", "apbn", "ekonomi", "keuangan", "modal", "emiten"
    ],
    "consumer_retail_fnb": [
        "konsumen", "ritel", "retail", "fnb", "f&b", "makanan", "minuman",
        "restoran", "kopi", "produk", "brand", "merek", "supermarket",
        "minimarket", "waralaba", "umkm", "belanja", "e-commerce",
        "konsumsi", "pasar"
    ],
    "energy_mining": [
        "tambang", "pertambangan", "minerba", "mineral", "batubara",
        "batu bara", "nikel", "emas", "tembaga", "smelter", "hilirisasi",
        "esdm", "rkab", "migas", "minyak", "gas", "energi", "bbm",
        "pertamina", "pln", "listrik", "panas bumi"
    ],
    "healthcare_pharma": [
        "kesehatan", "medis", "rumah sakit", "dokter", "obat", "farmasi",
        "vaksin", "bpjs kesehatan", "klinik", "pasien", "penyakit",
        "virus", "covid", "alat kesehatan", "laboratorium"
    ],
    "property_construction": [
        "properti", "property", "konstruksi", "infrastruktur", "apartemen",
        "rumah", "perumahan", "real estate", "gedung", "semen", "jalan tol",
        "proyek", "pembangunan", "kontraktor", "ikn", "kawasan industri"
    ],
    "technology_telecom": [
        "teknologi", "digital", "ai", "artificial intelligence", "startup",
        "aplikasi", "internet", "data center", "cloud", "telekomunikasi",
        "telkom", "telkomsel", "indosat", "xl", "5g", "jaringan",
        "siber", "keamanan siber", "software", "gadget", "platform"
    ],
    "transport_automotive": [
        "transportasi", "otomotif", "kendaraan", "mobil", "motor",
        "mobil listrik", "ev", "bus", "truk", "kereta", "pesawat",
        "kapal", "pelabuhan", "bandara", "logistik", "jalan", "tol",
        "taksi", "ojek", "penerbangan"
    ],
}


# =========================================================
# Utility functions
# =========================================================

def normalize_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("\u200b", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def truncate_words(text, max_words=350):
    words = normalize_text(text).split()
    return " ".join(words[:max_words])


def score_label(text, keywords):
    text = f" {text.lower()} "
    score = 0

    for kw in keywords:
        kw_norm = kw.lower().strip()
        if not kw_norm:
            continue

        if " " in kw_norm:
            if kw_norm in text:
                score += 2
        else:
            pattern = r"\b" + re.escape(kw_norm) + r"\b"
            if re.search(pattern, text):
                score += 1

    return score


def assign_weak_label(row):
    title = normalize_text(row.get("Judul", ""))
    content = truncate_words(row.get("Content", ""), max_words=80)

    tags = []
    for col in ["tag1", "tag2", "tag3", "tag4", "tag5"]:
        if col in row:
            tags.append(normalize_text(row.get(col, "")))

    tag_text = " ".join(tags)

    # Title and editorial tags are weighted higher than content.
    weak_text = f"{title} {title} {title} {tag_text} {tag_text} {tag_text} {content}".lower()

    scores = {
        label: score_label(weak_text, keywords)
        for label, keywords in INDUSTRY_TAXONOMY.items()
    }

    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]

    if best_score <= 0:
        return None

    sorted_scores = sorted(scores.values(), reverse=True)

    # Drop very ambiguous labels when top two scores are equal.
    if len(sorted_scores) > 1 and sorted_scores[0] == sorted_scores[1]:
        return None

    return best_label


def build_model_text(row):
    title = normalize_text(row.get("Judul", ""))
    content = truncate_words(row.get("Content", ""), max_words=MAX_CONTENT_WORDS)
    return f"Title: {title}\nContent: {content}".strip()


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# =========================================================
# Load and prepare data
# =========================================================

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

print(f"Raw rows: {len(df):,}")
print(f"Columns: {list(df.columns)}")

required_cols = ["Judul", "Content"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df["Judul"] = df["Judul"].apply(normalize_text)
df["Content"] = df["Content"].apply(normalize_text)

df = df[(df["Judul"] != "") | (df["Content"] != "")].copy()

if "Link" in df.columns:
    df = df.drop_duplicates(subset=["Link"])
else:
    df = df.drop_duplicates(subset=["Judul", "Content"])

print(f"Rows after cleaning/dedup: {len(df):,}")

print("\nGenerating weak labels...")
df["label"] = df.apply(assign_weak_label, axis=1)
df = df.dropna(subset=["label"]).copy()

label_counts = df["label"].value_counts()
print("\nWeak label distribution before filtering:")
print(label_counts)

valid_labels = label_counts[label_counts >= MIN_SAMPLES_PER_CLASS].index.tolist()
df = df[df["label"].isin(valid_labels)].copy()

print("\nWeak label distribution after filtering:")
print(df["label"].value_counts())

print("\nBalancing dataset...")
balanced_parts = []

for label, group in df.groupby("label"):
    n = min(len(group), MAX_SAMPLES_PER_CLASS)
    balanced_parts.append(group.sample(n=n, random_state=RANDOM_SEED))

df_model = pd.concat(balanced_parts, ignore_index=True)
df_model = df_model.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

df_model["text"] = df_model.apply(build_model_text, axis=1)

labels = sorted(df_model["label"].unique().tolist())
label2id = {label: idx for idx, label in enumerate(labels)}
id2label = {idx: label for label, idx in label2id.items()}

df_model["labels"] = df_model["label"].map(label2id).astype(int)

print("\nFinal modeling dataset:")
print(df_model["label"].value_counts())
print(f"Total modeling rows: {len(df_model):,}")
print(f"Labels: {labels}")

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

save_json(label2id, ARTIFACT_DIR / "label2id.json")
save_json({str(k): v for k, v in id2label.items()}, ARTIFACT_DIR / "id2label.json")
save_json(INDUSTRY_TAXONOMY, ARTIFACT_DIR / "industry_taxonomy.json")

df_model[["Judul", "Content", "label", "labels", "text"]].to_csv(
    ARTIFACT_DIR / "modeling_dataset_sample.csv",
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# Train / validation / test split
# =========================================================

train_df, temp_df = train_test_split(
    df_model,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=df_model["labels"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df["labels"]
)

print("\nSplit sizes:")
print(f"Train: {len(train_df):,}")
print(f"Validation: {len(val_df):,}")
print(f"Test: {len(test_df):,}")

save_json(
    {
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "labels": labels,
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "max_samples_per_class": MAX_SAMPLES_PER_CLASS,
        "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
        "model_name": MODEL_NAME,
    },
    ARTIFACT_DIR / "training_config.json"
)


# =========================================================
# Tokenization
# =========================================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_ds = Dataset.from_pandas(train_df[["text", "labels"]].reset_index(drop=True))
val_ds = Dataset.from_pandas(val_df[["text", "labels"]].reset_index(drop=True))
test_ds = Dataset.from_pandas(test_df[["text", "labels"]].reset_index(drop=True))


def tokenize_batch(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )


print("Tokenizing...")
train_ds = train_ds.map(tokenize_batch, batched=True)
val_ds = val_ds.map(tokenize_batch, batched=True)
test_ds = test_ds.map(tokenize_batch, batched=True)

train_ds = train_ds.remove_columns(["text"])
val_ds = val_ds.remove_columns(["text"])
test_ds = test_ds.remove_columns(["text"])

train_ds.set_format("torch")
val_ds.set_format("torch")
test_ds.set_format("torch")


# =========================================================
# Model
# =========================================================

print("\nLoading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    label2id=label2id,
    id2label={int(k): v for k, v in id2label.items()}
)

model.config.label2id = label2id
model.config.id2label = {idx: label for label, idx in label2id.items()}
model.config.num_labels = len(labels)

# =========================================================
# Metrics
# =========================================================

def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    y_pred = np.argmax(logits, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    precision_macro, recall_macro, _, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "f1_macro": macro_f1,
        "f1_weighted": weighted_f1,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
    }


# =========================================================
# Training arguments, version-safe
# =========================================================

training_kwargs = {
    "output_dir": str(ARTIFACT_DIR / "training_runs"),
    "learning_rate": LEARNING_RATE,
    "per_device_train_batch_size": TRAIN_BATCH_SIZE,
    "per_device_eval_batch_size": EVAL_BATCH_SIZE,
    "num_train_epochs": NUM_EPOCHS,
    "weight_decay": 0.01,
    "save_strategy": "epoch",
    "logging_strategy": "steps",
    "logging_steps": 50,
    "load_best_model_at_end": True,
    "metric_for_best_model": "f1_macro",
    "greater_is_better": True,
    "save_total_limit": 2,
    "report_to": [],
    "fp16": torch.cuda.is_available(),
}

signature_params = inspect.signature(TrainingArguments.__init__).parameters

if "eval_strategy" in signature_params:
    training_kwargs["eval_strategy"] = "epoch"
else:
    training_kwargs["evaluation_strategy"] = "epoch"

training_args = TrainingArguments(**training_kwargs)

# =========================================================
# Trainer, version-safe
# =========================================================

trainer_kwargs = {
    "model": model,
    "args": training_args,
    "train_dataset": train_ds,
    "eval_dataset": val_ds,
    "compute_metrics": compute_metrics,
}

trainer_signature = inspect.signature(Trainer.__init__).parameters

if "processing_class" in trainer_signature:
    trainer_kwargs["processing_class"] = tokenizer
elif "tokenizer" in trainer_signature:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = Trainer(**trainer_kwargs)

print("\nStarting training...")
trainer.train()


# =========================================================
# Evaluation
# =========================================================

print("\nEvaluating validation set...")
val_metrics = trainer.evaluate(val_ds)

print("\nEvaluating test set...")
test_output = trainer.predict(test_ds)
test_metrics = compute_metrics((test_output.predictions, test_output.label_ids))

print("\nValidation metrics:")
print(val_metrics)

print("\nTest metrics:")
print(test_metrics)

save_json(
    {
        "validation": {k: float(v) for k, v in val_metrics.items() if isinstance(v, (int, float, np.floating))},
        "test": {k: float(v) for k, v in test_metrics.items()},
    },
    ARTIFACT_DIR / "metrics.json"
)


# =========================================================
# Save final model
# =========================================================

print("\nSaving model artifacts...")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))

save_json(label2id, MODEL_DIR / "label2id.json")
save_json({str(k): v for k, v in id2label.items()}, MODEL_DIR / "id2label.json")
save_json(INDUSTRY_TAXONOMY, MODEL_DIR / "industry_taxonomy.json")

print("\nDONE.")
print(f"Model saved to: {MODEL_DIR}")
print(f"Artifacts saved to: {ARTIFACT_DIR}")