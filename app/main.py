from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from pathlib import Path
import json
import re

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# =========================================================
# App config
# =========================================================

app = FastAPI(
    title="Industry Relevance Model API",
    version="1.0.1"
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "artifacts" / "indobert_industry_model"

MAX_CONTENT_WORDS = 350
MAX_LENGTH = 256
TOP_K = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# Label display mapping
# =========================================================

LABEL_DISPLAY_MAP = {
    "agriculture_fisheries": "Agriculture & Fisheries",
    "banking_finance": "Banking & Finance",
    "consumer_retail_fnb": "Consumer, Retail & F&B",
    "energy_mining": "Energy & Mining",
    "healthcare_pharma": "Healthcare & Pharma",
    "property_construction": "Property & Construction",
    "technology_telecom": "Technology & Telecom",
    "transport_automotive": "Transport & Automotive",
}


def display_label(label: str) -> str:
    if not label:
        return "Unknown Industry"

    label = str(label).strip()

    return LABEL_DISPLAY_MAP.get(
        label,
        label.replace("_", " ").title()
    )


# =========================================================
# Request schema
# =========================================================

class PredictRequest(BaseModel):
    input_type: Optional[str] = "text"
    title: Optional[str] = ""
    content: Optional[str] = ""
    text: Optional[str] = ""


# =========================================================
# Utility functions
# =========================================================

def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text: str) -> str:
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\u200b", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def truncate_words(text: str, max_words: int = MAX_CONTENT_WORDS) -> str:
    words = normalize_text(text).split()
    return " ".join(words[:max_words])


def build_model_input(title: str, content: str) -> str:
    title = normalize_text(title)
    content = truncate_words(content, MAX_CONTENT_WORDS)

    return f"Title: {title}\nContent: {content}".strip()


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [sentence.strip() for sentence in sentences if len(sentence.strip()) >= 20]

    return sentences


def find_matched_keywords(text: str, raw_label: str, max_keywords: int = 8) -> List[str]:
    text_lower = f" {normalize_text(text).lower()} "
    keywords = industry_taxonomy.get(raw_label, [])

    matched = []

    for keyword in keywords:
        keyword_norm = keyword.lower().strip()

        if not keyword_norm:
            continue

        if " " in keyword_norm:
            if keyword_norm in text_lower:
                matched.append(keyword)
        else:
            pattern = r"\b" + re.escape(keyword_norm) + r"\b"
            if re.search(pattern, text_lower):
                matched.append(keyword)

    return matched[:max_keywords]


def find_supporting_sentence(content: str, raw_label: str) -> List[str]:
    sentences = split_sentences(content)
    keywords = industry_taxonomy.get(raw_label, [])

    if not sentences:
        short_text = truncate_words(content, 60)
        return [short_text] if short_text else []

    best_sentence = sentences[0]
    best_score = 0

    for sentence in sentences:
        sentence_lower = sentence.lower()
        score = 0

        for keyword in keywords:
            keyword_norm = keyword.lower().strip()

            if keyword_norm and keyword_norm in sentence_lower:
                score += 1

        if score > best_score:
            best_score = score
            best_sentence = sentence

    return [best_sentence]


def build_explanation(raw_label: str, confidence: float, matched_keywords: List[str]) -> str:
    label_display = display_label(raw_label)
    confidence_pct = round(confidence * 100)

    if matched_keywords:
        keywords_text = ", ".join(matched_keywords[:5])

        return (
            f"Artikel ini diklasifikasikan sebagai {label_display} dengan confidence "
            f"{confidence_pct}% karena memuat konteks dan istilah yang berkaitan "
            f"dengan sektor tersebut, seperti {keywords_text}."
        )

    return (
        f"Artikel ini diklasifikasikan sebagai {label_display} dengan confidence "
        f"{confidence_pct}% karena pola teksnya paling dekat dengan kategori tersebut "
        f"berdasarkan hasil model IndoBERT."
    )


# =========================================================
# Load model artifacts
# =========================================================

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

label2id = load_json(MODEL_DIR / "label2id.json")
id2label_raw = load_json(MODEL_DIR / "id2label.json")
industry_taxonomy = load_json(MODEL_DIR / "industry_taxonomy.json")

id2label = {int(key): value for key, value in id2label_raw.items()}

print(f"Loading model from: {MODEL_DIR}")
print(f"Using device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")


# =========================================================
# Real model inference
# =========================================================

def predict_with_model(title: str, content: str) -> Dict[str, Any]:
    model_input = build_model_input(title, content)

    encoded = tokenizer(
        model_input,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    with torch.no_grad():
        outputs = model(**encoded)
        probabilities = F.softmax(outputs.logits, dim=-1)[0]

    top_probabilities, top_ids = torch.topk(probabilities, k=TOP_K)

    top_3 = []

    for rank, (class_id, probability) in enumerate(
        zip(top_ids.tolist(), top_probabilities.tolist()),
        start=1
    ):
        raw_label = id2label[int(class_id)]
        label_display = display_label(raw_label)

        top_3.append({
            "rank": rank,
            "label": label_display,
            "raw_label": raw_label,
            "confidence": float(probability)
        })

    top_label_display = top_3[0]["label"]
    top_label_raw = top_3[0]["raw_label"]
    top_confidence = top_3[0]["confidence"]

    combined_text = f"{title} {content}"

    matched_keywords = find_matched_keywords(
        text=combined_text,
        raw_label=top_label_raw
    )

    supporting_sentences = find_supporting_sentence(
        content=content or title,
        raw_label=top_label_raw
    )

    reason = build_explanation(
        raw_label=top_label_raw,
        confidence=top_confidence,
        matched_keywords=matched_keywords
    )

    return {
        "prediction": {
            "top_label": top_label_display,
            "raw_top_label": top_label_raw,
            "top_confidence": top_confidence,
            "top_3": top_3
        },
        "explanation": {
            "reason": reason,
            "matched_keywords": matched_keywords,
            "supporting_sentences": supporting_sentences
        }
    }


# =========================================================
# API endpoints
# =========================================================

@app.get("/")
def root():
    return {
        "status": "running",
        "service": "Industry Relevance Model API",
        "version": "1.0.1",
        "model": "IndoBERT",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_dir": str(MODEL_DIR)
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }


@app.post("/predict-explain")
def predict_explain(request: PredictRequest):
    title = normalize_text(request.title or "")
    content = normalize_text(request.content or request.text or "")

    if not title and not content:
        return {
            "status": "error",
            "input_type": "text",
            "message": "title, content, or text is required."
        }

    result = predict_with_model(title, content)

    return {
        "status": "success",
        "input_type": "text",
        "input": {
            "title": title,
            "content": content
        },
        **result
    }