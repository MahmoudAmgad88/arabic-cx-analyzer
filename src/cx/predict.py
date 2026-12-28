"""Local CPU inference. Run from the repository root with python -m src.cx.predict."""
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline,
)

from .ner import extract_entities
from .preprocess import light_preprocess

ROOT = Path(__file__).resolve().parents[2]
NER_ID = "CAMeL-Lab/bert-base-arabic-camelbert-da-ner"


# Safetensors conversion from the upstream NER repository (PR 1).
NER_REVISION = "ffc8ae4ccbc951047dac526147cb0ffb4a10373c"


def load_ner(source=None):
    """Pin the default NER weights and keep local Safetensors overrides working."""
    name = str(source or os.getenv("CX_NER_MODEL") or NER_ID)
    options = {"revision": NER_REVISION} if name == NER_ID else {}
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, **options)
    model = AutoModelForTokenClassification.from_pretrained(
        name, use_safetensors=True, **options
    ).eval()
    return pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=-1,
    )


class Analyzer:
    def __init__(self, model_dir=ROOT / "models", ner_source=None):
        model_dir = Path(model_dir)
        sentiment_dir = model_dir / "sentiment_camelbert"
        intent_file = model_dir / "intent_baseline.joblib"
        for item in (sentiment_dir / "config.json", intent_file):
            if not item.is_file():
                raise FileNotFoundError(f"Missing model artifact: {item}")
        self.tokenizer = AutoTokenizer.from_pretrained(sentiment_dir, local_files_only=True)
        self.sentiment = AutoModelForSequenceClassification.from_pretrained(
            sentiment_dir, local_files_only=True
        ).eval()
        self.labels = {int(i): name for i, name in self.sentiment.config.id2label.items()}
        if self.labels != {0: "negative", 1: "neutral", 2: "positive"}:
            raise ValueError("Expected the fine-tuned Session 2 checkpoint and label order.")
        # Use only the trusted pipeline you trained locally in Session 1.
        self.intent = joblib.load(intent_file)
        self.ner = load_ner(ner_source)

    @torch.inference_mode()
    def analyze(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise ValueError("Use a non-empty message up to 500 characters.")
        start = perf_counter()
        cleaned = light_preprocess(text)
        inputs = self.tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=64)
        probs = self.sentiment(**inputs).logits[0].float().softmax(dim=-1)
        winner = int(probs.argmax())
        # The complete Session 1 scikit-learn pipeline handles intent preprocessing.
        intent_probs = self.intent.predict_proba([text])[0]
        index = int(intent_probs.argmax())
        entities = extract_entities(text, self.ner(text))
        return {
            "sentiment": {"label": self.labels[winner], "score": float(probs[winner])},
            "intent": {"label": str(self.intent.classes_[index]), "score": float(intent_probs[index])},
            "entities": entities,
            "sentiment_truncated": len(self.tokenizer.encode(cleaned, truncation=False)) > 64,
            "latency_ms": round((perf_counter() - start) * 1000, 2),
        }


if __name__ == "__main__":
    analyzer = Analyzer()
    for message in ["النت مش شغال من امبارح", "طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة"]:
        print(json.dumps(analyzer.analyze(message), ensure_ascii=False, indent=2))
