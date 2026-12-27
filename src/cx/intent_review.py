from pathlib import Path

import pandas as pd


SEED = 42

df = pd.read_csv(
    "data/raw/synthetic_intent.csv"
)

samples = []

for intent, group in df.groupby("intent"):

    # Select three messages from each template
    selected = (
        group.groupby("template_id")
        .sample(n=3, random_state=SEED)
    )

    # Select two additional distinct templates
    remaining = group.drop(selected.index)

    extra = (
        remaining.groupby("template_id")
        .sample(n=1, random_state=SEED)
        .sample(n=2, random_state=SEED)
    )

    samples.append(pd.concat([selected, extra]))

review_df = pd.concat(samples)

review_df = review_df.sample(
    frac=1, random_state=SEED
).reset_index(drop=True)

assert len(review_df) == 100
assert review_df["message_id"].is_unique
assert review_df["template_id"].nunique() == 30
assert review_df["intent"].value_counts().eq(20).all()

print("Review distribution:")
print(review_df["intent"].value_counts())

review = review_df[["message_id", "text"]].copy()

review["human_intent"] = ""
review["natural"] = ""
review["ambiguous"] = ""
review["suggested_correction"] = ""

output = Path("data/raw/intent_manual_review.csv")

if output.exists():
    raise FileExistsError("Review file already exists.")

review.to_csv(output, index=False, encoding="utf-8-sig")

print("\nReview samples:", len(review))
print("Templates covered:", review_df["template_id"].nunique())
print("Saved to:", output)