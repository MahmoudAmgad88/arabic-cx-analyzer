# Arabic CX Analyzer

**Egyptian Arabic · Sentiment classification · Intent routing · Entity extraction**

[Results](#results) · [Local predictions](#local-predictions) · [Fine-tuning](#fine-tuning) · [Run locally](#run-locally) · [Data and leakage](#data-and-leakage) · [Error analysis](#error-analysis) · [Interview questions](#interview-questions) · [Next experiments](#next-experiments)

> **النت مش شغال من امبارح**  
> “The internet hasn't worked since yesterday.”

The local prototype routed this message to **technical_issue** and predicted **neutral** sentiment. A customer can describe an outage without using emotional language. A support queue that only looks for negative sentiment could miss this case.

This personal project explores three questions in Arabic customer support. What is the customer trying to do? How does the message sound? Which names, locations or identifiers should follow it to the agent?

**Start here.** The [baseline notebook](notebooks/01_eda.ipynb), [Colab fine-tuning notebook](notebooks/02_finetune_colab.ipynb), [training loop](scripts/camelbert_batch2.py), [aggregate results](results/session_2/6f08118018d0/three_model_comparison.csv) and [local inference code](src/cx/predict.py) are available in this repository. The integrated predictions below come from a Windows CPU run. The [quick start](#run-locally) explains how to recreate the model artifacts, which are excluded from Git.

## Results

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

The 2,110 sentiment test tweets and 100 synthetic intent test messages remain reserved. These are validation and diagnostic results. Performance on real customer conversations remains unknown.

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

## The one-minute explanation

> I built an Arabic customer-message prototype that predicts sentiment and intent and extracts entities. After removing duplicate and overlapping tweets, I compared a character TF-IDF baseline with a Transformer on the same validation rows. Fine-tuning raised macro-F1 from 67.27% to 74.38%. Then I checked what improved. Compared with the off-the-shelf Transformer, the tuned model found 141 more neutral messages but missed 11 more negatives. That matters if the service team cares most about missed complaints. The intent model also exposed a weakness in my synthetic validation design. It got all 100 examples right, then missed six of ten fresh phrasings. I would validate routing on independently written Egyptian messages before acting on the scores.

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

The [FastAPI app](api/main.py) exposes `GET /health` and `POST /analyze`. Try `{"text":"طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة"}` in the local `/docs` page. The [API tests](tests/test_cx_session3.py) use a substitute analyzer for routing and validation. The two measured examples above came from the CLI. The trained-model HTTP check is still pending.

## Data and leakage

**Why check twice?** `شكرا جزيلا` and `شكرًا جزيلا` start as different strings. Removing diacritics turns them into the same model input. Replacing account names and URLs can also collapse distinct messages.

```mermaid
flowchart TD
    A["10,547 Arabic tweets"] --> B["8,437 original training rows"]
    A --> T["2,110 reserved test rows"]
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

**For complaint triage**, the reference model recovered 82.09% of negative tweets and the tuned model recovered 79.35%. The tuned model's higher negative precision (75.77% versus 67.07%) raised its negative F1. The preferred operating point depends on the cost of a missed complaint relative to an unnecessary escalation.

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

## Interview questions

67 short answers grouped by topic. For a five-minute review, start with the [one-minute explanation](#the-one-minute-explanation), then open **Metrics and model selection** and **Fine-tuning, inference and model trade-offs**. Try answering aloud before reading each answer.

<details>
<summary><strong>Problem framing and evidence</strong> · 7 questions</summary>

**1. What is the difference between sentiment and intent?**  
Sentiment describes the attitude. Intent describes the customer's goal. A calm cancellation request and an angry one can have the same intent.

**2. Why two classifiers?**  
The label sets and training sources differ. Separate pipelines let me evaluate and replace either task independently. They cannot enforce consistency between outputs.

**3. Why use tweets for customer experience?**  
They offer Arabic sentiment, dialect and sarcasm labels for a first benchmark. Transcripts add turn-taking, recognition errors and missing context. I need in-domain evaluation before making service claims.

**4. How do you define the five intents?**  
Billing covers money, technical issues cover faults, cancellation covers stopping a service, inquiry covers general information, and complaint covers dissatisfaction without a more specific request.

**5. What if one message has two intents?**  
I prioritize the explicit requested action. In “النت بيفصل وعايز ألغي”, cancellation is primary. Multi-label classification could preserve both if the workflow needed it.

**6. How does intent differ from NER?**  
Intent identifies a goal. Named entity recognition locates spans such as a person or organization. The prototype uses separate patterns to extract order IDs and phone numbers.

**7. What can you claim today?**  
I measured sentiment on a held-out validation split, tested synthetic intent generalization and ran integrated local inference. NER quality, production latency and live business impact remain open.

</details>

<details>
<summary><strong>Data quality and experiment design</strong> · 10 questions</summary>

**8. Why decode the Hugging Face labels?**  
Reading `split.features[col].names` ties IDs to the dataset's own vocabulary. The model target is `sentiment`. The older `original_sentiment` annotation stays out of the features.

**9. What is label noise here?**  
Identical text sometimes has conflicting targets. Subjectivity or missing context could explain a disagreement. The rows alone cannot tell us which label is correct.

**10. Why avoid majority voting?**  
Nearly all conflicting texts appeared exactly twice with different labels. Voting ties, and keeping the first record depends on row order. I excluded those groups and documented the cost.

**11. What is a normalization collision?**  
Different raw messages become identical after cleaning. I compared raw text and both processed views before fitting, removing matches from training while preserving test rows.

**12. What counts as leakage even without duplicate text?**  
Fitting IDF on all documents lets validation frequencies affect training. Learning thresholds on test labels also biases the final estimate. Fit transformations on training and choose settings on validation.

**13. Why three splits and why stratify?**  
Training fits parameters, validation guides choices, and the held-out test estimates performance after selection. Stratifying by sentiment keeps class shares similar. It does not guarantee dialect balance.

**14. Did cleaning bias the dataset?**  
I compared label, dialect and sarcasm shares before and after cleaning. Overall changes were small, but Gulf representation fell and ambiguous cases were excluded. A sensitivity analysis could quantify the effect.

**15. What is confounding here?**  
Source is related to dialect mix and sentiment mix. A pooled Egyptian–MSA difference may reflect which sources contributed examples. Compare within source before claiming a dialect effect.

**16. What is shortcut learning?**  
A classifier may exploit an incidental correlation, such as a topic phrase unique to one synthetic intent. Evaluate on messages where the shortcut no longer works.

**17. Why exclude sarcasm and dialect from the model?**  
They are human annotations unavailable for a typical incoming message. I reserve them for auditing. A predicted dialect feature would need its own evaluation.

</details>

<details>
<summary><strong>Arabic preprocessing and tests</strong> · 10 questions</summary>

**18. What does the light cleaner do?**  
Unicode NFC normalization, URL and mention placeholders, then whitespace cleanup. The stronger baseline cleaner also removes common diacritics and tatweel, folds alef forms and ى, and limits repeated letters.

**19. Why normalize Arabic at all?**  
Variants such as `أ` and `ا` fragment character counts. Folding them lets forms share features. Some distinctions disappear, so I keep the raw message.

**20. Why keep negation and emojis?**  
Removing مش from `مش كويسة` reverses meaning. Emojis can carry affect. Preserving them in text does not guarantee each emoji survives frequency filtering.

**21. Why reduce long letter runs to two?**  
It limits variation in `حلووووو` while keeping doubled letters. The cap is a heuristic. Reducing emphasis can also remove useful signal.

**22. Why leave taa marbuta optional?**  
Mapping ة to ه may join informal spellings of خدمة and خدمه, but also merges different forms. The recorded baseline leaves the option off.

**23. Where can regex cleaning fail?**  
A URL pattern that consumes all non-whitespace characters can swallow an attached hashtag or emoji. I would add regression tests before changing that rule.

**24. Why preserve original text for NER?**  
Normalization can change spelling and offsets. Preserve the original spans or maintain an offset map so extracted entities point to the right characters.

**25. Why use lighter cleaning for a Transformer?**  
A pretrained tokenizer may benefit from original spelling and emphasis. Compare cleaning variants on validation and choose sequence length from actual subword percentiles.

**26. What is idempotency?**  
Cleaning twice should give the same output as cleaning once. The suite checks one representative example. More diverse cases could expose exceptions.

**27. How do you test preprocessing?**  
Parameterized cases cover spelling, mentions, URLs, whitespace, repeated letters, emoji, negation and mixed scripts. Invalid input must raise TypeError. Passing tests says nothing by itself about classification quality.

</details>

<details>
<summary><strong>Model mechanics and memory</strong> · 10 questions</summary>

**28. Why TF-IDF instead of raw counts?**  
It gives less relative weight to terms common across documents. The vectorizer uses sublinear term frequency and smoothed inverse document frequency, then scales each nonempty row to unit L2 length.

**29. Can you write the formula?**  
For a term appearing c times, `tf = 1 + ln(c)` when c is positive. With N training documents and df containing the term, `idf = ln((1+N)/(1+df)) + 1`. Multiply before normalization.

**30. Why character n-grams for Egyptian Arabic?**  
`ممتازة` and `ممتازه` share ممت, متا and تاز. Overlapping fragments tolerate some spelling and affix changes. A word-level comparison would be needed to measure the advantage.

**31. What do the vectorizer settings mean?**  
`analyzer="char"` spans 3–5 characters, including across spaces. `min_df=2` filters single-document fragments and `max_features=100000` caps vocabulary size.

**32. Why a sparse matrix?**  
The 6,770 × 100,000 matrix had 1,404,946 nonzeros and 99.7925% sparsity. Its CSR arrays used 16.10 MiB versus 5,165.10 MiB dense. Avoid materializing the full dense matrix.

**33. Why logistic regression?**  
It is a fast linear classifier for sparse inputs. Each class has a weight vector and bias. Softmax converts the scores into probabilities. Short local features limit its handling of context.

**34. How does regularization work?**  
L2 regularization discourages large coefficients. The recorded configuration used `C=1`, the inverse strength, `lbfgs` and up to 1,000 iterations. Stronger regularization can reduce overfitting or cause underfitting.

**35. What happens at fit and predict time?**  
Fit learns the vocabulary, IDF and classifier weights on training data. Predict reuses all three. Unseen features are ignored. If none survive, the intercepts drive the prediction.

**36. Why a pipeline and why pass raw text?**  
The vectorizer calls the same custom preprocessor during training and prediction. Passing raw text keeps cleanup inside one reusable object and reduces training-serving skew.

**37. How expensive was training?**  
The notebook recorded 4.17 s default, 4.72 s balanced and 0.079 s intent. Compressed models were about 2.93 MiB and 0.032 MiB. These are local run observations, not inference benchmarks.

</details>

<details>
<summary><strong>Metrics and model selection</strong> · 11 questions</summary>

**38. Why macro-F1?**  
It averages one F1 per class with equal weight. A neutral-only classifier gets 50.21% validation accuracy and about 22.28% macro-F1. Positive-class failures matter even when positives are rare.

**39. How do you explain precision and recall?**  
Precision asks how many predicted positives were correct. Recall asks how many actual positives were found. The default model got 56/72 predicted positives right but found only 56/193 true positives.

**40. How do accuracy, balanced accuracy and weighted F1 differ?**  
Accuracy counts correct rows. Balanced accuracy averages recall across classes. Weighted F1 averages each class F1 in proportion to its true support. F1 is the harmonic mean of precision and recall.

**41. How does balanced weighting work?**  
For class c the weight is `N / (K × n_c)`. The training weights were 0.9898 negative, 0.6637 neutral and 2.0703 positive. They scale loss contributions without duplicating rows.

**42. Why change only one parameter?**  
Keeping examples, feature settings and optimizer fixed isolates the observed effect of class weights. Repeated splits or paired uncertainty estimates would strengthen the evidence.

**43. Why did accuracy barely change?**  
The diagonal changed by +28 negative, −83 neutral and +58 positive. That is three extra correct predictions, or 0.25 points of accuracy, alongside 4.93 points of macro-F1.

**44. Would you accept lower accuracy?**  
Yes, if the chosen objective improves and important error costs stay acceptable. Here accuracy rose slightly, but positive precision fell by 25.73 points.

**45. Is weighting always better?**  
No. It may increase false alarms. I would define the cost of missed complaints and unnecessary escalations, then validate the operating point against those costs.

**46. Why evaluate Egyptian Arabic separately?**  
It is the target dialect, but only 262 validation tweets are Egyptian. The balanced LR baseline had negative recall of 79.39% and neutral recall of 49.32%. The overall averages hide that gap.

**47. Did sarcasm cause the lower macro-F1?**  
The association is real in this split, but the class mix differs sharply. Only two sarcastic examples were positive. Compare class-matched groups and collect more minority examples.

**48. Is a probability of 0.8 equivalent to 80% reliability?**  
Only if calibration supports it. Check empirical frequencies in probability bins and evaluate calibration on separate data before using thresholds for escalation.

</details>

<details>
<summary><strong>Synthetic data, review and deployment</strong> · 11 questions</summary>

**49. Why generate intent messages?**  
They make a small, reproducible prototype possible without customer logs. Fixed wording, topic cues, equal priors and single-label messages simplify the task.

**50. What did the human review establish?**  
A person confirmed an AI-assisted sample of 20 per intent across 30 templates. Eight sounded unnatural and 13 were ambiguous. The labels stayed unchanged. This was assisted quality control.

**51. Why hide generated labels and when is kappa useful?**  
Blind labeling reduces anchoring. Cohen's kappa adjusts agreement for chance. An AI draft informed by the generator and then confirmed by a person cannot establish independent human reliability.

**52. How did you prevent template leakage?**  
I kept entire template IDs together, split four/one/one per intent and checked normalized text overlap. Repeated topic phrases remained a separate shortcut.

**53. How can 100% validation coexist with 4/10?**  
All validation topics were familiar. New phrases such as الواي فاي واقع exposed vocabulary gaps. The ten examples are probes, too few for a reliable field estimate.

**54. What would improve the intent dataset first?**  
Collect independently written, consented Egyptian messages. Hold out topics and speakers, include typos and Arabizi, and define how to label multi-intent and out-of-scope cases.

**55. Why did praise predict cancellation?**  
The classifier must select one of five classes. A praise-only message has no suitable label. Evaluate an unknown class or a validation-tuned abstention policy.

**56. Why keep notebooks and modules?**  
The notebook makes exploration and results easy to inspect. Modules make transformations reusable and testable. A clean restart helps expose hidden notebook state.

**57. How did you verify serialization?**  
I reloaded both pipelines and compared validation predictions. I also checked sentiment probabilities with a numerical tolerance. A clean-environment load remains a separate check.

**58. How would you serve and monitor it?**  
Load trusted models once, validate input, test the API and measure CPU latency percentiles. Monitor errors, class mix, unknown messages and dialect-level metrics using reviewed labels.

**59. How did you compare CAMeLBERT fairly?**  
I reused the saved validation rows, aligned class names and reported the same subgroup metrics. The reference model shares data sources with the evaluation set, so I flag possible overlap.

</details>

<details>
<summary><strong>Fine-tuning, inference and model trade-offs</strong> · 8 questions</summary>

**60. Why choose 64 tokens?**  
I measured tokenized training lengths with special tokens. The longest was 63 and the 99th percentile was 47. Dynamic padding reduces work further on batches of short messages.

**61. Why give cross-entropy raw logits?**  
Cross-entropy computes the log probabilities internally. Applying softmax first would change the objective. I use softmax for inference scores and argmax for the winning label.

**62. What happens in one training step?**  
I clear gradients, run a forward pass, scale the loss, backpropagate, unscale, clip the gradient norm and take an optimizer step. I advance the learning rate schedule only when the optimizer actually updates the weights.

**63. Why restore Epoch 1?**  
Validation macro-F1 decreased from 74.38% to 74.20% and validation loss increased. With patience of one, Epoch 1 remained the best saved checkpoint even though training loss kept falling.

**64. How could a higher F1 hide more missed complaints?**  
Compared with the reference checkpoint, negative precision improved while negative recall fell. I would evaluate recall and the human review workload at several thresholds on representative customer messages.

**65. How do you avoid a label-order bug?**  
I inspect each checkpoint's id2label mapping and remap the output columns by class name. Reference index 0 means positive, while index 0 in my model means negative.

**66. How would you score NER?**  
Count a true positive only when the message ID, start, end and entity type all match the human annotation. Score phone and order rules separately from learned entity types so the easy patterns cannot hide weak recognition of names.

**67. What do two local timings tell you?**  
They show that two calls completed. For a benchmark, time model loading separately, warm up the process, repeat representative requests and report sample size, machine, concurrency, median and p95.

</details>

## Next experiments

| Open question | Evidence needed |
|---|---|
| Can another developer reproduce the Transformer run? | Rerun the published notebook in a clean runtime and compare the split counts, label map and aggregate metrics with the recorded run. |
| Which messages are missed? | Review all 20 sampled errors against complete text and record evidence for each category. |
| Does entity extraction generalize? | Label the 50 synthetic diagnostic messages independently and measure exact-span precision, recall and F1 by type. |
| Does the local API work with the trained weights? | Verify health, a valid Arabic request and invalid input. Measure repeat latency before setting service targets. |
| Would this work in a customer queue? | Evaluate on independently authored Egyptian messages, including unfamiliar topics, multi-intent requests and unknown cases. |

Containerization, continuous integration and a local PySpark report remain follow-up work. Keep raw customer data, annotated reviews, credentials and model binaries out of public commits.

[Back to results](#results)
