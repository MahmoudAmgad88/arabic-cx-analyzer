# Arabic CX Analyzer

**Egyptian Arabic · Sentiment classification · Intent routing · Entity extraction**

[Results](#results) · [Local predictions](#local-predictions) · [Fine-tuning](#fine-tuning) · [Run locally](#run-locally) · [Data and leakage](#data-and-leakage) · [Error analysis](#error-analysis) · [Next experiments](#next-experiments)

> **النت مش شغال من امبارح**  
> “The internet hasn't worked since yesterday.”

The local prototype routed this message to **technical_issue** and predicted **neutral** sentiment. A customer can describe an outage without using emotional language. A support queue that only looks for negative sentiment could miss this case.

This personal project explores three questions in Arabic customer support. What is the customer trying to do? How does the message sound? Which names, locations or identifiers should follow it to the agent?

**Start here.** The [baseline notebook](notebooks/01_eda.ipynb), [Colab fine-tuning notebook](notebooks/02_finetune_colab.ipynb), [training loop](scripts/camelbert_batch2.py), [aggregate results](results/session_2/6f08118018d0/three_model_comparison.csv) and [local inference code](src/cx/predict.py) are available in this repository. The integrated predictions below come from a Windows CPU run. The [quick start](#run-locally) explains how to recreate the model artifacts, which are excluded from Git.

## Results

### Held-out sentiment test

On 2,110 ArSarcasm tweets, fine-tuned CAMeLBERT improved macro-F1 by **4.53 percentage points** over balanced logistic regression. The gain was **7.51 points** on the 479 Egyptian tweets within that test set.

| Test group | Model | Accuracy | Macro-F1 | Negative recall |
|---|---|---:|---:|---:|
| All | TF-IDF + balanced LR | 68.77% | 64.82% | 72.91% |
| All | Fine-tuned CAMeLBERT-DA | **74.12%** | **69.35%** | **78.49%** |
| Egyptian | TF-IDF + balanced LR | 64.51% | 60.83% | 76.99% |
| Egyptian | Fine-tuned CAMeLBERT-DA | **71.40%** | **68.34%** | **78.24%** |

The 95% paired bootstrap intervals for the macro-F1 gain were +2.3 to +6.9 points overall and +3.1 to +12.2 points for Egyptian tweets. Each of 1,000 resamples used the same tweet indices for both classifiers. The intervals reflect sampling variation with fixed models. They exclude variation from retraining.

The comparison uses the checkpoint selected on validation. The off-the-shelf Transformer was evaluated only on validation. The synthetic intent test set remains reserved. Performance on customer conversations is unknown.

[Aggregate test metrics](results/final_test.csv) · [Evaluation code](scripts/final_test_eval.py)

### Validation and model selection

**Fine-tuned CAMeLBERT classified 918 of 1,195 validation tweets correctly.** That is 77 more than balanced logistic regression (LR). Macro-F1 improved by **7.11 percentage points**, from 67.27% to 74.38%.

| Sentiment model | Correct | Accuracy | Macro-F1 | Egyptian F1¹ | Sarcastic F1¹ |
|---|---:|---:|---:|---:|---:|
| TF-IDF + balanced LR | 841 | 70.38% | 67.27% | 65.92% | 43.55% |
| Off-the-shelf CAMeLBERT-DA | 824 | 68.95% | 68.41% | **71.11%** | 44.78% |
| **Fine-tuned CAMeLBERT-DA** | **918** | **76.82%** | **74.38%** | 70.46% | **45.90%** |

[Training history](results/session_2/6f08118018d0/history.csv) · [Confusion matrix](results/session_2/6f08118018d0/confusion_matrix.csv) · [Class-level counts](results/session_2/6f08118018d0/correct_by_class.csv) · [Comparison chart](results/session_2/6f08118018d0/three_model_comparison.png)

¹ Both subgroup columns report **sentiment macro-F1** on overlapping slices of the same validation set. The Egyptian slice has 262 tweets and the sarcastic slice has 192. The model predicts sentiment in both cases. It does not detect sarcasm.

- **Model choice.** Epoch 1 had the best overall validation macro-F1. The reference classifier led on the Egyptian slice by 0.65 points and classified two more Egyptian tweets correctly. That small lead warrants a larger in-domain comparison.
- **Intent.** A separate classifier got 100/100 synthetic validation messages right and only **4/10** independently phrased probes right. All validation topics also appeared in training. [See the diagnostic examples](#why-did-a-perfect-intent-score-fail-to-transfer).
- **Entities.** The local run recovered an Arabic-digit order ID and a location. Entity-level precision and recall remain unmeasured.

[Baseline summary](results/session_1_summary.csv) · [Class weighting](results/baseline_comparison.csv) · [Subgroup metrics](results/subgroup_metrics.csv) · [Intent challenge](results/intent_challenge.csv)

## Local predictions

These are the two recorded outputs from the integrated command-line run. Scores are rounded maximum class probabilities. They have not been calibrated.

| Message | Sentiment · score | Intent · score | Entities | Analysis time |
|---|---|---|---|---:|
| النت مش شغال من امبارح | neutral · 0.5321 | technical_issue · 0.4447 | None | 1,460.02 ms |
| طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة | neutral · 0.8233 | complaint · 0.3185 | ORDER ٤٨٣٩٢١ · LOC القاهرة | 68.10 ms |

Neither message exceeded the sentiment token limit. These two observations time the analysis function after model initialization. They do not establish steady-state throughput, API latency or a percentile. There are no gold labels for these two examples.

<details>
<summary><strong>Inspect the second output and the three inference paths</strong></summary>

```json
{
  "sentiment": {"label": "neutral", "score": 0.8233227133750916},
  "intent": {"label": "complaint", "score": 0.3184946365264252},
  "entities": [
    {"type": "ORDER", "text": "٤٨٣٩٢١", "start": 8, "end": 14},
    {"type": "LOC", "text": "القاهرة", "start": 24, "end": 31}
  ],
  "sentiment_truncated": false,
  "latency_ms": 68.1
}
```

```mermaid
flowchart TD
    A["Original message"] --> B["Light preprocessing"]
    B --> C["Fine-tuned CAMeLBERT"]
    A --> D["Intent TF-IDF and logistic regression"]
    A --> E["Token classification and ID patterns"]
    C --> F["Sentiment"]
    D --> G["Intent"]
    E --> H["Entity spans"]
    F --> I["One JSON response"]
    G --> I
    H --> I
```

- **Sentiment** uses `light_preprocess` and the fine-tuned three-class model. The older [baseline example](#run-locally) predicts negative on the outage message. The table above records the newer model's neutral prediction.
- **Intent** passes the original string to a saved scikit-learn pipeline. Its character TF-IDF vectorizer handles preprocessing internally. A top score of 0.3185 illustrates why forcing one of five labels can be risky.
- **Entities** use [CAMeLBERT-DA NER](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-ner) for names, places, organizations and miscellaneous entities. Regex handles Egyptian mobile numbers and order IDs. Identifier matches take precedence over overlapping model spans. Offsets are zero-based and end-exclusive, so `text[8:14]` returns `٤٨٣٩٢١`.

The Windows loader selected the [Safetensors conversion](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-ner/commit/ffc8ae4ccbc951047dac526147cb0ffb4a10373c) explicitly after the legacy NER checkpoint failed to load. The extraction rules are a prototype and can miss personal information.

</details>

## Fine-tuning

I fine-tuned [CAMeLBERT-DA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da) on the same 6,770 training rows used for the baseline. I selected checkpoints by validation macro-F1 so the largest class could not dominate the decision.

| Epoch | Train loss | Validation loss | Accuracy | Macro-F1 | Egyptian macro-F1 |
|---|---:|---:|---:|---:|---:|
| **1 · selected** | 0.7457 | **0.5852** | **76.82%** | **74.38%** | **70.46%** |
| 2 | 0.4608 | 0.6185 | 76.07% | 74.20% | 68.11% |

Training loss fell while validation loss rose. With patience set to one epoch, the loop stopped after Epoch 2 and reloaded Epoch 1. This pattern is consistent with early overfitting. One split cannot establish how stable the difference is.

<details>
<summary><strong>Training settings, label mapping and possible overlap</strong></summary>

| Decision | Recorded setting |
|---|---|
| Architecture | Full fine-tuning of 109,083,651 parameters, 12 encoder layers, hidden size 768, three output logits |
| Inputs | Lightly cleaned text. Dialect, source and sarcasm reserved for analysis |
| Token budget | Median 27, P95 41, P99 47, maximum 63 training tokens including special tokens. A cap of 32 would truncate 29.48% of rows. A cap of 64 retained all training rows |
| Batching | Dynamic padding to a multiple of eight, 16 examples per batch, 424 training batches and 75 validation batches |
| Optimization | Manual PyTorch loop on a Tesla T4, unweighted cross-entropy, AdamW at 2e-5, weight decay 0.01, gradient norm capped at 1.0 |
| Schedule | Three epochs maximum, 127 linear warmup steps, then linear decay. FP16 gradient scaling skipped one update in Epoch 1 |
| Validation | Evaluation mode with gradients disabled. Compare the same rows in their original order. Save the model and tokenizer at each completed epoch |

The local class order is negative, neutral, positive. The [reference checkpoint](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment) uses positive, negative, neutral. I mapped its outputs by label name before computing metrics.

**Reference limitation.** The reference model card lists ASTD, ArSAS and SemEval as fine-tuning sources. [ArSarcasm](https://github.com/iabufarha/ArSarcasm) reannotated tweets from ASTD and SemEval. Exact row overlap with the reference model's training data is unknown. Its score provides context with a possible overlap risk.

</details>

## Run locally

### 1. Prepare the baseline data and models

These steps reproduce the classical baseline workflow. Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from a terminal. The last command generates or replaces the local synthetic CSV.

```bash
git clone https://github.com/MahmoudAmgad88/arabic-cx-analyzer.git
cd arabic-cx-analyzer
uv sync --locked --python 3.12
uv run python -m pytest -q tests/test_preprocess.py
uv run python -m src.cx.intent_data
```

Open [01_eda.ipynb](notebooks/01_eda.ipynb) in VS Code using the project's `.venv` kernel. The first dataset load needs network access. **Before using Run All**, check the local review file, the model export path and the last README-writing cell below.

<details>
<summary><strong>Reproduce the experiments, load a model and avoid overwriting this guide</strong></summary>

1. **Sentiment.** Run the notebook from the top through the sentiment results export. It loads [ArSarcasm](https://huggingface.co/datasets/iabufarha/ar_sarcasm), decodes its labels, audits the splits and trains both variants. Seed 42 controls splitting. The dataset revision is unpinned, so compare counts before comparing scores.
2. **Intent annotations.** The repository ignores local data and models. If you already have `data/raw/intent_manual_review_Human_Confirmed.csv`, use it. Otherwise run `uv run python -m src.cx.intent_review` once. Complete the 100 sampled rows in `intent_manual_review.csv` and save a UTF-8 copy under the confirmed filename. Use `human_intent`, binary `natural` and `ambiguous` flags, and optional `suggested_correction`. Preserve IDs. The sampler refuses to overwrite an existing review.
3. **Intent model.** Continue at the cell loading `synthetic_intent.csv`. The merge uses `message_id` and keeps the generated Arabic text. Only reviewed labels override the generator. If you skip the review for a quick model-only rerun, load the generated CSV, set `intent_df["final_intent"] = intent_df["intent"]`, skip review-dependent cells, then run the split through the challenge. The recorded review changed zero labels. This shortcut cannot reproduce the human review.
4. **Portability.** The intent save cell resets `PROJECT_ROOT` to a Windows drive. Remove that assignment elsewhere and keep the root detected earlier. If NumPy warns about shuffling pandas strings, use `templates = group["template_id"].unique().to_numpy(copy=True)` for the Arrow-backed array, or `np.array(group["template_id"].unique(), copy=True)` for either backend. Recheck split sizes and overlap.
5. **Documentation.** Skip the final notebook cell that writes the earlier README section. It can append a second summary. Keep generated data, model binaries and raw personal details out of commits.

After training the two baseline pipelines, run this example from the project root in Python. Load only trusted, locally generated artifacts.

```python
from pathlib import Path
import joblib

models = Path("models")
sentiment = joblib.load(models / "sentiment_baseline.joblib")
intent = joblib.load(models / "intent_baseline.joblib")
messages = ["النت مش شغال من امبارح"]
print(sentiment.predict(messages)[0], intent.predict(messages)[0])
# Recorded output: negative technical_issue
```

| Where to look | What to inspect |
|---|---|
| [Text cleaning](src/cx/preprocess.py) · [Baseline factory](src/cx/baseline.py) | Arabic normalization, light preprocessing and character TF-IDF with logistic regression |
| [Preprocessing tests](tests/test_preprocess.py) | 22 cases covering spelling, invalid inputs, negation, emoji and more |
| [Generator](src/cx/intent_data.py) · [Review sampler](src/cx/intent_review.py) | Recreate 600 examples and a 100-row review sample |
| [pyproject.toml](pyproject.toml) · [uv.lock](uv.lock) | Declared dependencies and resolved versions |
| [Sentiment metadata](results/baseline_metadata.json) · [Intent metadata](results/intent_metadata.json) | Run settings, scores and model sizes |
| `data/processed/` · `models/` | Local Parquet splits and compressed joblib pipelines |

The notebook recorded scikit-learn 1.10.0 and a warning about explicit `C`. Retain the locked environment for comparisons. For an upgrade, check equivalent regularization and rerun the baseline before comparing models.

</details>

### 2. Fine-tune in Colab

Open [02_finetune_colab.ipynb](notebooks/02_finetune_colab.ipynb) on a GPU runtime. Upload [camelbert_batch2.py](scripts/camelbert_batch2.py) and [camelbert_batch3.py](scripts/camelbert_batch3.py) to `/content/` before running the notebook. The `%run -i` calls reuse variables from previous cells. Supply only `train.parquet` and `validation.parquet` from the baseline notebook's `data/processed/` directory when prompted.

The training loop saves checkpoints under `MyDrive/Arabic_CX/session_2/`. In the export cell, set `MODEL_PATH = BEST_DIR` to use the best checkpoint from your own run. The saved example path points to Epoch 1 of the recorded experiment. The manual review and NER annotation prompts can be paused with `q`. Entity metrics require all 50 labels.

### 3. Run the local analyzer

Extract the exported sentiment weights, tokenizer and config directly into `models/sentiment_camelbert/`. The intent pipeline should be at `models/intent_baseline.joblib`. Use trusted artifacts you generated. The [NER loader](src/cx/predict.py) downloads its pinned Safetensors revision on first use. Set `CX_NER_MODEL` to a compatible local NER folder for offline use.

```bash
uv run python -m pytest -q tests/test_cx_session3.py
uv run python -m src.cx.predict
uv run python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The [FastAPI app](api/main.py) exposes `GET /health` and `POST /analyze`. Try `{"text":"طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة"}` in the local `/docs` page. The [API tests](tests/test_cx_session3.py) use a substitute analyzer for routing and validation. The two measured examples above came from the CLI. A local Uvicorn run with the trained models returned HTTP 200 for `GET /health` and one Arabic `POST /analyze` request. The response included sentiment, intent and entity fields. This verifies the HTTP path for one input. Prediction quality and service throughput require separate evaluation.

## Data and leakage

**Why check twice?** `شكرا جزيلا` and `شكرًا جزيلا` start as different strings. Removing diacritics turns them into the same model input. Replacing account names and URLs can also collapse distinct messages.

```mermaid
flowchart TD
    A["10,547 Arabic tweets"] --> B["8,437 original training rows"]
    A --> T["2,110 held-out test rows"]
    B --> C["8,286 after removing 151 conflicting rows"]
    C --> D["8,103 after removing 183 remaining duplicates"]
    D --> E["7,973 after removing 130 test overlaps"]
    E --> F["7,965 after normalization checks"]
    F --> G["6,770 training"]
    F --> H["1,195 validation"]
```

<details>
<summary><strong>Explore the original distributions, text lengths and sources</strong></summary>

![Original training distributions of sentiment, dialect, sarcasm and message length in words.](docs/figures/eda.png)

| Raw training data | Observed | Why it matters |
|---|---|---|
| Sentiment | Neutral 4,262 · Negative 2,813 · Positive 1,362 | A constant neutral prediction already covers 50.52% of training |
| Dialect | MSA 5,652 · Egyptian 1,904 · Levant 439 · Gulf 414 · Magreb 28 | A few errors can dominate small groups |
| Sarcasm | 1,337 sarcastic · 7,100 other | 88.33% of sarcastic training tweets were negative |
| Whitespace words | Mean 14.72 · Median 15 · P90 23 · P95 24 · P99 27 · Max 32 | Measure subword lengths separately before Transformer training |
| Quality | 0 missing or blank tweets · 8,178 distinct texts · 259 repeated occurrences | Examine repeated groups before keeping a single row |

**Sentiment mix within dialect** · Raw training percentages. MSA means Modern Standard Arabic.

| Dialect | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Egyptian | 49.37 | 30.57 | 20.06 |
| Gulf | 38.16 | 42.27 | 19.57 |
| Levant | 41.00 | 34.62 | 24.37 |
| Magreb | 57.14 | 28.57 | 14.29 |
| MSA | 26.88 | 59.18 | 13.94 |

The negative share differed by 22.49 points between Egyptian and MSA tweets. Source may explain part of that gap. Egyptian representation was 41.93% in ASTD and 16.79% in SemEval before cleaning. After raw cleaning, negative shares were 55.29% and 26.68% respectively. Compare dialects **within each source** before drawing conclusions about language. These samples cannot establish how Egyptian speakers generally feel.

</details>

<details>
<summary><strong>Audit the cleaning decisions and the cost of exclusion</strong></summary>

- **Conflicting targets.** Of 75 conflicting texts, 74 appeared twice and one appeared three times. Majority voting would tie for the pairs. Removing all 151 rows avoided arbitrary targets but may discard difficult examples.
- **Counting duplicates.** The first 259 repeated occurrences included 76 extra copies inside conflicting groups. That leaves 183 to remove after excluding those groups. Some dialect labels also disagreed, so picking one copy can affect subgroup counts.
- **Raw overlap.** Removed 130 matching training rows using held-out text only. This changes the original training protocol, which matters when comparing published scores.
- **Normalized overlap.** The TF-IDF and light text views had six and five extra occurrences. Each exposed one conflicting group and one train–test overlap. Taking the union and deduplicating removed eight more rows. Checks covered exact strings in both views. Near-duplicates can remain.
- **Selection effects.** After raw cleaning, the largest absolute share changes were 0.30 points for sentiment, 0.57 for dialect and 0.04 for sarcasm. Gulf representation fell from 4.91% to 4.34%. Small aggregate shifts can matter to smaller groups.
- **Split.** Stratified 85/15 by sentiment after cleaning. Positive share was 16.10% in training and 16.15% in validation. Egyptian representation was 1,559/6,770 and 262/1,195. The vectorizer learned only from the 6,770 training rows.

</details>

## Error analysis

### Which predictions changed after fine-tuning?

The tuned model got **193** validation messages right that the reference model missed. The reverse happened on **99** messages. Both were correct on 725 and both missed 178. The net gain was 94, concentrated in neutral messages.

| Gold label | Support | Correct · reference | Correct · tuned | Change | Reference F1 | Tuned F1 |
|---|---:|---:|---:|---:|---:|---:|
| Negative | 402 | 330 | 319 | −11 | 73.83% | 77.52% |
| Neutral | 600 | 337 | 478 | +141 | 66.67% | 79.67% |
| Positive | 193 | 157 | 121 | −36 | 64.74% | 65.94% |

**On the negative sentiment class**, the reference model recovered 82.09% of negative tweets and the tuned model recovered 79.35%. The tuned model's higher negative precision (75.77% versus 67.07%) raised its negative F1. Assess missed complaints separately using labeled complaint examples and the cost of unnecessary escalation.

<details>
<summary><strong>Fine-tuned confusion matrix and the most useful error checks</strong></summary>

Rows are gold labels. Columns are predicted labels.

| Actual ↓ / Predicted → | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | **319** | 64 | 19 |
| Neutral | 88 | **478** | 34 |
| Positive | 14 | 58 | **121** |

Of 277 errors, **244 (88.1%)** involved neutral as either the true or predicted class. The largest cell was neutral → negative (88). The 19 negative → positive errors deserve separate review if complaints are prioritized by sentiment.

Sarcastic tweets had 80.73% accuracy and 45.90% macro-F1. Of those 192 tweets, 174 were negative, 16 neutral and just two positive. Always predicting negative would achieve 90.63% accuracy on this slice. The tuned model's positive F1 of 13.33% is especially sensitive to the two positive examples.

The notebook sampled 20 errors. Full human review is pending. Reported speech, missing context, negation and ambiguous annotations are hypotheses to examine on the complete messages.

</details>

### What changed with class weighting?

![Correct labels by sentiment before and after class weighting. Gains in negative and positive recall offset losses on neutral tweets.](docs/figures/weighting.png)

The balanced model recovered **28 negative and 58 positive** predictions while losing **83 neutral** ones. That left just **three extra correct messages** out of 1,195. The benefit depends on which errors matter.

<details>
<summary><strong>Compare both confusion matrices, per-class scores and business costs</strong></summary>

![Validation confusion matrices for default and balanced sentiment classifiers. The exact counts follow.](docs/figures/sentiment-matrices.png)

Rows are true labels. Columns are predictions. Each entry below shows **default → balanced** counts.

| Actual ↓ / Predicted → | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | **267 → 295** | 132 → 75 | 3 → 32 |
| Neutral | 72 → 95 | **515 → 432** | 13 → 73 |
| Positive | 49 → 32 | 88 → 47 | **56 → 114** |

| Validation metric | Default | Balanced | Change (pp) |
|---|---:|---:|---:|
| Accuracy | 70.13% | 70.38% | +0.25 |
| Balanced accuracy | 60.42% | 68.15% | +7.73 |
| Macro-F1 | 62.34% | 67.27% | +4.93 |
| Weighted F1 | 68.30% | 70.62% | +2.31 |
| Negative recall | 66.42% | 73.38% | +6.97 |
| Neutral recall | 85.83% | 72.00% | −13.83 |
| Positive recall | 29.02% | 59.07% | +30.05 |

| Class | Support | Precision, default → balanced | F1, default → balanced |
|---|---:|---:|---:|
| Negative | 402 | 68.81% → 69.91% | 67.59% → 71.60% |
| Neutral | 600 | 70.07% → 77.98% | 77.15% → 74.87% |
| Positive | 193 | 77.78% → 52.05% | 42.26% → 55.34% |

**Decision.** Select balanced LR by macro-F1 for this experiment. For complaint triage, review the 32 negative tweets predicted as positive, up from three. If those errors carry a high cost, compare explicit costs and routing thresholds before using predictions to prioritize cases. The experiment uses one split.

</details>

### Where does balanced logistic regression struggle?

<details>
<summary><strong>Compare Egyptian Arabic, MSA and sarcasm with sample counts</strong></summary>

![Subgroup accuracy compared with macro-F1. The largest discrepancy appears in sarcastic tweets.](docs/figures/subgroups.png)

| Group | Support − / neutral / + | Accuracy | Macro-F1 | Negative recall | Positive recall |
|---|---|---:|---:|---:|---:|
| All | 402 / 600 / 193 | 70.38% | 67.27% | 73.38% | 59.07% |
| Egyptian | 131 / 73 / 58 | 69.47% | 65.92% | 79.39% | 72.41% |
| MSA | 218 / 478 / 110 | 72.95% | 66.59% | 72.02% | 50.00% |
| Sarcastic | 174 / 16 / 2 | 77.60% | 43.55% | 81.03% | 1/2 |
| Non-sarcastic | 228 / 584 / 191 | 68.99% | 65.12% | 67.54% | 59.16% |
| Egyptian sarcastic | 83 / 8 / 1 | 80.43% | 49.98% | 83.13% | 1/1 |

**Egyptian Arabic.** The classifier got 182 of 262 right. Negative F1 reached 80.93%. Neutral recall was only 36/73, or 49.32%. A 0.67-point macro-F1 gap to MSA alone tells us little about robustness. The groups have different class mixes.

**Sarcasm.** Always predicting negative on the sarcastic subset would get 174/192 correct, or 90.63% accuracy, and only 31.69% macro-F1. The model's 43.55% macro-F1 beats that reference. Its 21.57-point gap to non-sarcastic tweets mixes class imbalance, sample size and possibly linguistic difficulty. One successful positive prediction in the Egyptian sarcastic subgroup cannot establish reliable recall.

[Raw subgroup counts](results/subgroup_support.csv) · [Raw scores](results/subgroup_metrics.csv)

</details>

### Why did a perfect intent score fail to transfer?

Every validation sentence used a held-out template, yet **all 25 topic phrases also appeared in training**. A simple lookup of the training topic phrases correctly identified all 100 validation intents. This shows the split can be solved using topic words alone. The classifier's exact reasoning remains unverified.

<details>
<summary><strong>Study the intent matrix, the ten challenge messages and the topic lookup experiment</strong></summary>

The [generator](src/cx/intent_data.py) combines 5 intents × 6 templates × 5 topics × 4 prefixes. It generated 600 distinct strings. Each intent contributed 4 training, 1 validation and 1 test template, yielding 400/100/100 rows. Exact templates and normalized messages were disjoint across splits.

The AI-assisted review covered 100 messages across 30 templates, with human confirmation. The review marked 92 natural and 13 ambiguous. Those categories can overlap. Zero labels changed. Suggested rewrites stayed separate. Agreement with generator labels is not independent evidence of accuracy.

![Synthetic validation confusion matrix. Each intent has 20 correct predictions and zero errors.](docs/figures/intent-matrix.png)

| Egyptian message | Expected | Predicted |
|---|---|---|
| كل ما أكلمكم محدش بيرد عليا | complaint | technical_issue |
| الموظف قفل السكة في وشي | complaint | technical_issue |
| انتوا خصمتوا مني فلوس ليه | billing | complaint |
| دفعت الفاتورة ولسه ظاهر إني مدفعتش | billing | **billing** |
| الواي فاي واقع من الصبح | technical_issue | complaint |
| الموبايل مش لاقط شبكة خالص | technical_issue | **technical_issue** |
| اقفلولي الخدمة دي نهائي | cancellation | **cancellation** |
| مش محتاج الباقة دي تاني شيلوها | cancellation | billing |
| عندكم فرع في مدينة نصر | inquiry | billing |
| إيه أحدث عروض الخطوط الجديدة | inquiry | **inquiry** |

The model missed both complaints. Each of the other four intents had one success and one failure. Ten hand-written probes reveal failure modes but cannot estimate live accuracy.

**Try the topic lookup** after the notebook's intent split. The rule sees training topics and validation text only. It abstains if no topic matches or matches disagree.

```python
rules = intent_train.set_index("topic")["final_intent"].to_dict()

def lookup(text):
    hits = {label for phrase, label in rules.items() if phrase in text}
    return next(iter(hits)) if len(hits) == 1 else "unknown"

print(intent_val["text"].map(lookup).eq(intent_val["final_intent"]).sum())
# 100 out of 100 in this split
```

**A stronger evaluation** would hold out topics as well as templates and add independently authored Egyptian samples from different speakers. Include complaints that mention billing, cancellation requests without the word إلغاء, ambiguous cases and messages outside the taxonomy.

</details>

<details>
<summary><strong>Inspect the earlier classical baseline predictions and a diagnostic test</strong></summary>

| Notebook input | Sentiment | Intent | What to investigate |
|---|---|---|---|
| النت مش شغال من امبارح | negative | technical_issue | A straightforward symptom and request |
| الفاتورة عالية جدا الشهر ده | positive | billing | The topic is recognized, but the dissatisfaction is missed |
| خدمة العملاء سيئة جدا | positive | complaint | The two classifiers can disagree even on explicit criticism |
| شكرا على الخدمة الممتازة | positive | cancellation | No appreciation or unknown class is available |
| برافو عليكم قطعتوا النت وقت الاجتماع | positive | technical_issue | Praise can signal sarcasm in context |

To test negation, compare `عندي مشكلة` with `مفيش مشكلة` and `المشكلة اتحلت`. Change one phrase at a time, inspect the predicted scores, then check more examples before assigning a cause. These are proposed probes.

</details>

## Next experiments

| Open question | Evidence needed |
|---|---|
| Can another developer reproduce the Transformer run? | Rerun the published notebook in a clean runtime and compare the split counts, label map and aggregate metrics with the recorded run. |
| Which messages are missed? | Review all 20 sampled errors against complete text and record evidence for each category. |
| Does entity extraction generalize? | Label the 50 synthetic diagnostic messages independently and measure exact-span precision, recall and F1 by type. |
| How does the API behave under load? | Measure latency and throughput after warm-up under realistic concurrency. |
| Would this work in a customer queue? | Evaluate on independently authored Egyptian messages, including unfamiliar topics, multi-intent requests and unknown cases. |

Containerization, continuous integration and a local PySpark report remain follow-up work. Keep raw customer data, annotated reviews, credentials and model binaries out of public commits.

[Back to results](#results)
