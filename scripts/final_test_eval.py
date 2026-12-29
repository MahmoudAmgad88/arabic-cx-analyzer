"""One-time evaluation on the reserved ArSarcasm test split (2,110 tweets).

Put this file in scripts/ and run from the repository root:
    uv run python scripts/final_test_eval.py

Rule: run it once, report whatever it says, and change no model afterwards.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))  # the saved pipeline imports src.cx.preprocess
NAMES = ["negative", "neutral", "positive"]
OUT = ROOT / "results" / "final_test.csv"


def predict_transformer(folder, texts, batch=32):
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval()
    assert [net.config.id2label[i] for i in range(3)] == NAMES, net.config.id2label
    preds = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=64, return_tensors="pt")
            preds += net(**enc).logits.argmax(-1).tolist()
            print(f"\r{min(i + batch, len(texts))}/{len(texts)}", end="", flush=True)
    print()
    return np.array([NAMES[p] for p in preds])


def macro(y, p):
    return f1_score(y, p, labels=NAMES, average="macro", zero_division=0)


def main():
    if OUT.exists():
        sys.exit(f"{OUT} already exists. The test set is for one final run.")
    df = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    assert len(df) == 2110 and set(df.sentiment) == set(NAMES)
    y = df.sentiment.to_numpy()
    preds = {
        "TF-IDF + LR": np.asarray(joblib.load(ROOT / "models" / "sentiment_baseline.joblib")
                                  .predict(df.tweet.tolist())),
        "Fine-tuned CAMeLBERT": predict_transformer(
            ROOT / "models" / "sentiment_camelbert", df.text_transformer.tolist()),
    }
    slices = {"overall": np.ones(len(df), bool), "egypt": df.dialect.eq("egypt").to_numpy()}
    rows = []
    for group, m in slices.items():
        for name, p in preds.items():
            rows.append(dict(group=group, model=name, n=int(m.sum()),
                             accuracy=accuracy_score(y[m], p[m]), macro_f1=macro(y[m], p[m]),
                             negative_recall=recall_score(y[m], p[m], labels=["negative"],
                                                          average="macro", zero_division=0)))
    table = pd.DataFrame(rows).round(4)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))

    # Paired bootstrap: is the macro-F1 gain larger than sampling noise?
    rng = np.random.default_rng(42)
    lr, bert = preds.values()
    for group, m in slices.items():
        idx = np.flatnonzero(m)
        diffs = []
        for _ in range(1000):
            s = rng.choice(idx, len(idx))
            diffs.append(macro(y[s], bert[s]) - macro(y[s], lr[s]))
        lo, hi = np.percentile(diffs, [2.5, 97.5]) * 100
        print(f"{group}: macro-F1 gain over LR, 95% interval {lo:+.1f} to {hi:+.1f} points")


if __name__ == "__main__":
    main()
