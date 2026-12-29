<div align="center">

# Arabic CX Analyzer

**Sentiment, intent and entity extraction for Arabic customer messages, with a focus on Egyptian Arabic**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Transformers 5.27](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)
![CAMeLBERT-DA](https://img.shields.io/badge/Model-CAMeLBERT--DA-0A8F7F)
![scikit-learn 1.10](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI 0.170](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)
![uv lockfile](https://img.shields.io/badge/uv-lockfile-52667F)
![Arabic NLP](https://img.shields.io/badge/NLP-Arabic-172F47)

[Results](#key-results) · [Architecture](#system-architecture) · [Data](#dataset-and-data-engineering) · [Fine-tuning](#transformer-fine-tuning) · [Error analysis](#error-analysis-and-trade-offs) · [API](#api-and-inference) · [Setup](#installation-and-reproducibility) · [Limitations](#limitations-and-maturity)

</div>

This project takes an Arabic customer message and returns its sentiment, its likely intent and the entities an agent needs, such as an order number or a location. It covers the full path from data auditing and a classical baseline to Transformer fine-tuning, one held-out test and local FastAPI inference. On 2,110 held-out tweets, fine-tuned CAMeLBERT raised sentiment macro-F1 from **64.82% to 69.35%**. On the 479 Egyptian tweets in that set, it rose from **60.83% to 68.34%**.

| Input | Sentiment | Intent | Entities |
|:---:|---|---|---|
| طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة<br>"Order number 483921 is delayed in Cairo" | neutral (0.82) | complaint (0.32) | ORDER `٤٨٣٩٢١`<br>LOC `القاهرة` |

This is a real output from the trained models. The customer has a problem but uses no emotional words, so a queue that filters on negative sentiment would miss the message. The intent score of 0.32 is low, and [the intent section](#intent-classification-and-synthetic-data) explains why it should not be trusted yet.

| Capability | Approach | Evidence so far |
|---|---|---|
| Sentiment, 3 classes | Fine-tuned CAMeLBERT-DA | Held-out test, 2,110 tweets |
| Intent, 5 classes | Character TF-IDF and logistic regression | 100/100 on synthetic validation, **4/10** on new phrasings |
| Entities, 6 types | CAMeLBERT-DA NER plus regex rules | Rules unit-tested, model quality not yet measured |
| HTTP API | FastAPI, CPU, one process | Smoke-tested with the trained models |

> [!IMPORTANT]
> The sentiment models are trained and tested on tweets, and the intent model on generated messages. Performance on real customer conversations is unknown.

<details>
<summary><strong>Full table of contents</strong></summary>

1. [Business problem](#business-problem)
2. [Key results](#key-results)
3. [System architecture](#system-architecture)
4. [Dataset and data engineering](#dataset-and-data-engineering)
5. [Exploratory analysis](#exploratory-analysis)
6. [Arabic text preprocessing](#arabic-text-preprocessing)
7. [Classical baseline](#classical-baseline)
8. [Transformer fine-tuning](#transformer-fine-tuning)
9. [Evaluation method](#evaluation-method)
10. [Error analysis and trade-offs](#error-analysis-and-trade-offs)
11. [Intent classification and synthetic data](#intent-classification-and-synthetic-data)
12. [Named entity recognition](#named-entity-recognition)
13. [API and inference](#api-and-inference)
14. [Testing](#testing)
15. [Installation and reproducibility](#installation-and-reproducibility)
16. [Project structure](#project-structure)
17. [Engineering decisions](#engineering-decisions)
18. [Limitations and maturity](#limitations-and-maturity)
19. [Roadmap](#roadmap)
20. [References and licenses](#references-and-licenses)

</details>

## Business problem

A contact centre has to decide which messages are urgent, which team should handle them, and which order or account they refer to. Each decision needs a different signal:

| Question | Task | If the model is wrong |
|---|---|---|
| How does the customer sound? | Sentiment | An upset customer read as positive may wait longer |
| What do they need? | Intent | The case goes to the wrong team and is transferred |
| What does it refer to? | Entities | The agent asks again, or opens the wrong order |

**Sentiment and intent are separate tasks.** "النت مش شغال من امبارح" ("the internet hasn't worked since yesterday") is a fault report in neutral language. The recorded local run labelled it `neutral` and `technical_issue`. The reverse also happens: an angry tweet about football is negative but is not a complaint to route.

**Egyptian Arabic makes each task harder.** Much Arabic NLP data is in Modern Standard Arabic (MSA), while customers write in dialect. Spelling is informal (`الإنترنت` and `الانترنت`), letters are stretched for emphasis (`حلووووو`), and prefixes and suffixes attach to words. Short words such as `مش` ("not") can reverse the meaning.

If each part is validated on real conversations, possible uses are queue prioritization, intent-based routing, pre-filled case fields and trend reporting. What exists today is a prototype for single short messages.

## Key results

### Held-out sentiment test

The model was chosen on validation data, then both classifiers were scored once on the reserved test split.

![Two panels. Test macro-F1 for all tweets is 64.82% for TF-IDF and 69.35% for CAMeLBERT. For the Egyptian subset it is 60.83% and 68.34%. The gains are 4.53 and 7.51 points, and both 95% intervals are above zero.](docs/figures/test-results.png)

| Test group | Model | Accuracy | Macro-F1 | Negative recall |
|---|---|---:|---:|---:|
| All, n = 2,110 | TF-IDF + balanced LR | 68.77% | 64.82% | 72.91% |
| All, n = 2,110 | **Fine-tuned CAMeLBERT-DA** | **74.12%** | **69.35%** | **78.49%** |
| Egyptian, n = 479 | TF-IDF + balanced LR | 64.51% | 60.83% | 76.99% |
| Egyptian, n = 479 | **Fine-tuned CAMeLBERT-DA** | **71.40%** | **68.34%** | **78.24%** |

LR is logistic regression. The Egyptian rows are a subset of the full test set, so the two groups are not independent confirmations.

| Macro-F1 gain over LR | Points | 95% paired bootstrap interval |
|---|---:|---:|
| All tweets | +4.53 | +2.3 to +6.9 |
| Egyptian subset | +7.51 | +3.1 to +12.2 |

**How to read the intervals.** Both exclude zero, so the gain is unlikely to come only from which tweets landed in the test set. The Egyptian interval is wider because the group is smaller, and the two intervals overlap, so this does not show that the Egyptian gain is larger. The intervals hold both trained models fixed and leave out the effect of a different training seed or data split.

**A smaller gain to note.** Negative recall on Egyptian tweets improved by only 1.25 points, and no interval was computed for it. Most of the Egyptian improvement comes from elsewhere.

[Test metrics](results/final_test.csv) · [Evaluation script](scripts/final_test_eval.py), which prints the intervals but does not save them to the CSV

### Validation and model selection

These scores were used to choose the model. They are not final results.

| Validation, n = 1,195 | Correct | Accuracy | Macro-F1 | Egyptian macro-F1 (n = 262) | Sarcastic macro-F1 (n = 192) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + balanced LR | 841 | 70.38% | 67.27% | 65.92% | 43.55% |
| Off-the-shelf CAMeLBERT-DA sentiment | 824 | 68.95% | 68.41% | **71.11%** | 44.78% |
| **Fine-tuned CAMeLBERT-DA** | **918** | **76.82%** | **74.38%** | 70.46% | **45.90%** |

- **LR is the baseline.** It uses the same training rows, so the comparison measures what the Transformer adds.
- **The off-the-shelf model is a reference.** [Its authors](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment) fine-tuned it on ASTD, ArSAS and SemEval. ArSarcasm reuses tweets from ASTD and SemEval, so some validation tweets may have been in its training data. It was **never scored on the test set**.
- **The reference led on Egyptian validation tweets** by 0.65 points, or two tweets. The fine-tuned model was selected on overall macro-F1.
- **"Sarcastic macro-F1" is sentiment quality on sarcastic tweets.** The project does not detect sarcasm.

![Slope chart. From validation to test, fine-tuned CAMeLBERT falls 5.03 points overall and 2.12 on Egyptian tweets. TF-IDF falls 2.45 overall and 5.09 on Egyptian tweets.](docs/figures/validation-vs-test.png)

Both models score lower on test. The fine-tuned model lost more overall, 5.03 points against 2.45, and its lead shrank from 7.11 to 4.53 points. Selecting a model on validation tends to make its validation score optimistic, and the two splits may also differ in content. The experiment does not separate these causes, so the test scores are the ones to quote.

[Three-model results](results/session_2/6f08118018d0/three_model_comparison.csv) · [Original comparison chart](results/session_2/6f08118018d0/three_model_comparison.png) · [Validation report](docs/session_2_validation.md)

## System architecture

### Inference

The analyzer runs its steps in order, in one process, on CPU.

```mermaid
flowchart TD
    IN["Arabic message"] --> V["Input check<br/>non-blank, up to 500 characters"]

    subgraph SENT["1. Sentiment"]
        direction LR
        S1["light_preprocess"] --> S2["Tokenizer, max 64 tokens"] --> S3["Fine-tuned CAMeLBERT-DA"]
    end

    subgraph INT["2. Intent, from the original text"]
        direction LR
        I1["preprocess_arabic<br/>inside the saved pipeline"] --> I2["Character TF-IDF + LR"]
    end

    subgraph ENT["3. Entities, from the original text"]
        direction LR
        E1["CAMeLBERT-DA NER"] --> E2["Phone and order rules"] --> E3["Drop model spans that<br/>overlap a rule match"]
    end

    V --> SENT --> INT --> ENT --> OUT["One JSON response"]

    classDef io fill:#172F47,stroke:#172F47,color:#FFFFFF
    classDef model fill:#0A6F63,stroke:#0A6F63,color:#FFFFFF
    classDef step fill:#DCE6F2,stroke:#52667F,color:#172F47
    class IN,OUT io
    class S3,I2,E1 model
    class V,S1,S2,I1,E2,E3 step
    style SENT fill:none,stroke:#52667F
    style INT fill:none,stroke:#52667F
    style ENT fill:none,stroke:#52667F
```

Arrows between the groups show execution order. No task uses another task's output.

### Training and evaluation

```mermaid
flowchart TD
    RAW["ArSarcasm<br/>8,437 train, 2,110 test"] --> AUD["Audit labels, duplicates, overlap"]
    AUD --> CLEAN["7,965 clean development rows"]
    CLEAN --> SPLIT["Stratified 85/15 split, seed 42"]
    SPLIT --> TR["6,770 training"]
    SPLIT --> VA["1,195 validation"]
    TR --> LR["TF-IDF + LR<br/>default and balanced"]
    TR --> BERT["Fine-tune CAMeLBERT-DA<br/>checkpoint per epoch"]
    LR --> SEL["Select on validation macro-F1"]
    BERT --> SEL
    VA --> SEL
    SEL --> ART["Saved model artifacts"]
    ART --> TEST["One held-out evaluation"]
    RAW -- "2,110 test rows" --> TEST
    TEST --> BOOT["Paired bootstrap comparison"]

    classDef data fill:#DCE6F2,stroke:#52667F,color:#172F47
    classDef model fill:#0A6F63,stroke:#0A6F63,color:#FFFFFF
    classDef eval fill:#172F47,stroke:#172F47,color:#FFFFFF
    class RAW,AUD,CLEAN,SPLIT,TR,VA,ART data
    class LR,BERT model
    class SEL,TEST,BOOT eval
```

<details>
<summary><strong>FastAPI request lifecycle</strong></summary>

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant P as Pydantic model
    participant A as Analyzer
    Note over F,A: Startup: lifespan loads the three models once
    C->>F: POST /analyze
    F->>P: Validate the JSON body
    alt Missing, blank or over 500 characters
        P-->>F: Validation error
        F-->>C: 422
    else Valid
        P-->>F: Original text, unchanged
        F->>A: analyze(text)
        A-->>F: Sentiment, intent, entities, timing
        F-->>C: 200 with JSON
    end
```

</details>

## Dataset and data engineering

[ArSarcasm](https://github.com/iabufarha/ArSarcasm) (Abu Farha and Magdy, 2020) contains 10,547 tweets taken from the SemEval 2017 and ASTD sentiment datasets. Its authors re-annotated them for sentiment, dialect and sarcasm. This project loads it from [Hugging Face](https://huggingface.co/datasets/iabufarha/ar_sarcasm).

| Field | Values | Use here |
|---|---|---|
| `tweet` | Text | Model input |
| `sentiment` | negative, neutral, positive | Target |
| `dialect` | egypt, gulf, levant, magreb, msa | Subgroup evaluation only |
| `sarcasm` | non-sarcastic, sarcastic | Subgroup evaluation only |
| `source` | semeval, astd | Bias checks only |
| `original_sentiment` | Label from the source dataset | Not used for training |

### From 8,437 training rows to 7,965

```mermaid
flowchart TD
    A["10,547 tweets"] --> B["8,437 original training rows"]
    A --> T["2,110 test rows, all kept"]
    B -->|"−151 conflicting labels"| C["8,286"]
    C -->|"−183 exact duplicates"| D["8,103"]
    D -->|"−130 exact test overlaps"| E["7,973"]
    E -->|"−8 found after normalization"| F["7,965 development rows"]
    F --> G["6,770 training"]
    F --> H["1,195 validation"]
    T -. "text only" .-> D
    T -. "text only" .-> E

    classDef keep fill:#0A6F63,stroke:#0A6F63,color:#FFFFFF
    classDef step fill:#DCE6F2,stroke:#52667F,color:#172F47
    classDef test fill:#172F47,stroke:#172F47,color:#FFFFFF
    class G,H keep
    class A,B,C,D,E,F step
    class T test
```

| Step | Removed | Why | Cost |
|---|---:|---|---|
| Conflicting labels | 151 | 75 texts appeared with different sentiment labels, and 74 of them were pairs with no majority | May remove genuinely ambiguous tweets |
| Exact duplicates | 183 | Repeats would count twice and could cross the split | Some copies had different dialect labels |
| Exact test overlap | 130 | The same text was in training and test | Differs from the original training split |
| Normalized collisions | 8 | Different strings became identical after cleaning | Negligible, 8 rows |

**Why check twice?** `شكرا جزيلا` and `شكرًا جزيلا` are different strings, but the baseline's cleaning removes the diacritic and makes them the same input. Two tweets that differ only in a username or link also become identical. A raw-text check misses this kind of leakage.

**How the test set was protected.** Test *text* was used to find and remove overlapping training rows. Test *labels* played no part in cleaning, training or selection. The evaluation script exits if its results file already exists.

<details>
<summary><strong>Audit details, split balance and what the checks do not cover</strong></summary>

- **Counting duplicates.** The first check found 259 repeated rows. Of these, 76 were extra copies inside the conflicting groups, which leaves 183.
- **Normalized audit.** The TF-IDF view had 6 duplicates and the Transformer view had 5. Each view also had one conflicting pair and one test overlap. The combined clean-up removed 8 rows.
- **Missing values.** No field was missing and no tweet was blank.
- **Effect on the mix.** The first three steps moved sentiment shares by at most 0.30 points. The largest dialect change was Gulf, from 4.91% to 4.34%.
- **Split balance.** Positive tweets are 16.10% of training and 16.15% of validation. Egyptian tweets are 1,559 of 6,770 (23.03%) and 262 of 1,195 (21.92%). The split was stratified by sentiment only.
- **Not covered.** Checks used exact strings, so near-duplicates can remain. Duplicates inside the test set were not audited.
- **Provenance.** The dataset revision is not pinned in the notebook. Compare row counts before comparing scores.

</details>

## Exploratory analysis

Counts in this section describe the 8,437 raw training rows.

![Four charts of the raw training data: sentiment, dialect, sarcasm and words per message.](docs/figures/eda.png)

| What it shows | Key number | Engineering decision |
|---|---|---|
| Sentiment is imbalanced | Neutral 50.52%, negative 33.34%, positive 16.14% | Use macro-F1 and test class weighting |
| Dialects are uneven | MSA 5,652, Egyptian 1,904, Levant 439, Gulf 414, Magreb 28 | Report Egyptian separately and make no Magreb claim |
| Sarcasm is mostly negative | 1,337 sarcastic tweets, 88.33% of them negative | Read sarcastic accuracy with care |
| Messages are short | Median 15 words, 99th percentile 27, maximum 32 | Measure subword lengths before setting a limit |

The charts describe tweets from two older datasets. They say nothing about how customers write to a company.

<details>
<summary><strong>Sentiment by dialect, and why source matters</strong></summary>

| Dialect | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Egyptian | 49.37% | 30.57% | 20.06% |
| Gulf | 38.16% | 42.27% | 19.57% |
| Levant | 41.00% | 34.62% | 24.37% |
| Magreb | 57.14% | 28.57% | 14.29% |
| MSA | 26.88% | 59.18% | 13.94% |

Egyptian tweets look much more negative than MSA tweets, but source is mixed in. ASTD is 41.93% Egyptian and SemEval is 16.79%. After the raw-text cleaning, 55.29% of ASTD tweets were negative against 26.68% of SemEval tweets. The gap may therefore reflect how each dataset was collected.

</details>

## Arabic text preprocessing

There are two functions in [`preprocess.py`](src/cx/preprocess.py). The Transformer gets light cleaning. The TF-IDF models get stronger normalization.

| Operation | `light_preprocess`<br>(Transformer) | `preprocess_arabic`<br>(TF-IDF) |
|---|:---:|:---:|
| Unicode NFC, whitespace clean-up | ✓ | ✓ |
| Links → `URL`, mentions → `USER` | ✓ | ✓ |
| Remove diacritics and tatweel | – | ✓ |
| Write alef forms `أ إ آ ٱ` as `ا`, and `ى` as `ي` | – | ✓ |
| Shorten 3 or more repeated Arabic letters to 2 | – | ✓ |
| Write `ة` as `ه` | – | Optional, off |
| Emojis, punctuation, digits, negation words | Kept | Kept |

Outputs from the repository code:

| Original | Transformer input | TF-IDF input |
|---|---|---|
| الإنتــرنت مش شغااااال 😡 | الإنتــرنت مش شغااااال 😡 | الانترنت مش شغاال 😡 |
| الخِدْمَة وحشة جداً @Vodafone | الخِدْمَة وحشة جداً USER | الخدمة وحشة جدا USER |
| على فكرة مش عاجبني | على فكرة مش عاجبني | علي فكرة مش عاجبني |

**Why two versions?** For TF-IDF, every spelling creates different features, so merging variants makes sparse counts more useful. That also loses information: in the last row, `على` ("on") becomes identical to the name `علي` ("Ali"). A contextual model has learned subwords from natural spelling, so the original form is kept.

**NER and intent receive the original message.** Entity offsets must point into the text the customer wrote. The intent pipeline applies `preprocess_arabic` itself.

<details>
<summary><strong>Details and an open question</strong></summary>

- Repeated letters are shortened to two, so real double letters survive. `الله` is unchanged and `حلووووو` becomes `حلوو`.
- The repeat rule covers Arabic letters only. `Allooooo` and `!!!!` are unchanged.
- Arabic and Western digits are not converted. The phone rule converts digits in a temporary copy of the same length, so offsets stay correct.
- There is no special negation handling. `مش` and `مفيش` are simply kept.
- **Open question.** The [CAMeLBERT-DA model card](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da) says diacritics and tatweel were removed from the pretraining text. `light_preprocess` keeps both. The effect has not been measured, and a retrained comparison would be needed to know whether removing them helps.

</details>

## Classical baseline

The baseline is a scikit-learn pipeline that turns character n-grams into TF-IDF features and classifies them with logistic regression. It trains in under five seconds and takes 2.93 MB on disk. It shows how much a much larger model needs to add.

**Why characters?** Arabic attaches prefixes and suffixes to words, and informal spelling varies. Character sequences still overlap when whole words do not match.

| Setting | Value |
|---|---|
| Features | Character n-grams, 3 to 5, `min_df=2`, sublinear TF, L2 norm |
| Vocabulary | 100,000 features, which is the configured cap |
| Classifier | Multinomial logistic regression, L2, `C=1.0`, `lbfgs`, up to 1,000 iterations |
| Class weights tested | None and `balanced` |
| Fitting | Vocabulary and IDF learned from the 6,770 training rows only |

### Effect of class weighting

![Correct predictions by class on validation. Balanced weighting gains 28 negative and 58 positive tweets and loses 83 neutral tweets.](docs/figures/weighting.png)

| Validation metric | Default | Balanced | Change (points) |
|---|---:|---:|---:|
| Accuracy | 70.13% | 70.38% | +0.25 |
| **Macro-F1** | 62.34% | **67.27%** | **+4.93** |
| Balanced accuracy | 60.42% | 68.15% | +7.73 |
| Negative recall | 66.42% | 73.38% | +6.97 |
| Neutral recall | 85.83% | 72.00% | −13.83 |
| Positive recall | 29.02% | 59.07% | +30.05 |

Accuracy barely moved, with three more correct tweets out of 1,195, while the kind of errors changed a lot. Weighting found 86 more negative and positive tweets and lost 83 neutral ones. It was selected on macro-F1.

**The cost.** Negative tweets predicted as positive rose from 3 to 32. For a complaint queue that is the most harmful error type, so this choice would need review before any real use.

<details>
<summary><strong>Confusion matrices and precision</strong></summary>

![Validation confusion matrices for default and balanced logistic regression.](docs/figures/sentiment-matrices.png)

| Class | Support | Precision, default → balanced | F1, default → balanced |
|---|---:|---:|---:|
| Negative | 402 | 68.81% → 69.91% | 67.59% → 71.60% |
| Neutral | 600 | 70.07% → 77.98% | 77.15% → 74.87% |
| Positive | 193 | 77.78% → 52.05% | 42.26% → 55.34% |

Weighting made the model predict positive more often. Positive recall doubled and positive precision fell by 25.73 points.

</details>

<details>
<summary><strong>The mathematics, sparsity and serialization</strong></summary>

Sublinear TF-IDF reduces the effect of repetition and gives more weight to rare n-grams:

```math
w_{t,d} = \left(1 + \ln f_{t,d}\right)\left(\ln\frac{1+N}{1+n_t} + 1\right)
```

Here *f* is the count of n-gram *t* in message *d*, *N* is the number of training messages and *n* is how many of them contain *t*. Each vector is then scaled to unit length.

Balanced weights are inversely proportional to class size:

```math
w_c = \frac{N}{K \cdot N_c}
```

| Class | Training rows | Weight |
|---|---:|---:|
| Negative | 2,280 | 0.9898 |
| Neutral | 3,400 | 0.6637 |
| Positive | 1,090 | 2.0703 |

- **Sparsity.** The training matrix is 99.79% zeros, about 208 active features per tweet. It uses 16.10 MB, against 5,165 MB if stored densely.
- **Serialization.** The whole pipeline is saved with joblib. The notebook reloads it and checks that predictions and probabilities match. It imports `src.cx.preprocess`, so that module must be available when loading.
- **Version risk.** scikit-learn 1.10 deprecates `C` in favour of `alpha = 1/C` and plans to remove it in 1.14. The lockfile pins 1.10.0.
- **Not tuned.** Only class weighting was compared. A search over n-grams and regularization could give a stronger baseline.

</details>

## Transformer fine-tuning

[CAMeLBERT-DA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da) is a BERT encoder pretrained on dialectal Arabic, about 5.8 billion words according to its model card. That matches the target language better than an MSA-only model. All 109,083,651 parameters were fine-tuned on the same 6,770 rows as the baseline.

| Setting | Value |
|---|---|
| Architecture | 12 layers, 12 attention heads, hidden size 768, new linear layer with 3 outputs |
| Input | `light_preprocess` text, maximum 64 tokens |
| Batching | 16 tweets, dynamic padding to a multiple of 8 |
| Loss | Cross-entropy without class weights |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 except on biases and normalization |
| Schedule | 127 linear warmup steps, then linear decay over 1,272 planned steps |
| Stability | Gradient norm clipped at 1.0, FP16 with gradient scaling |
| Selection | Up to 3 epochs, patience 1, best validation macro-F1 |
| Hardware | Tesla T4 on Google Colab, 2.07 GiB peak memory, under 50 seconds per epoch with validation |

[Recorded settings](results/session_2/6f08118018d0/settings.json) · [Training loop](scripts/camelbert_batch2.py) · [Colab notebook](notebooks/02_finetune_colab.ipynb)

### Training history

![Training loss falls from 0.7457 to 0.4608 while validation loss rises from 0.5852 to 0.6185. Validation macro-F1 moves from 74.38% to 74.20%, and from 70.46% to 68.11% on Egyptian tweets.](docs/figures/training-history.png)

| Epoch | Train loss | Validation loss | Accuracy | Macro-F1 | Egyptian macro-F1 |
|---|---:|---:|---:|---:|---:|
| **1, selected** | 0.7457 | **0.5852** | **76.82%** | **74.38%** | **70.46%** |
| 2 | 0.4608 | 0.6185 | 76.07% | 74.20% | 68.11% |

Epoch 1 had the best validation macro-F1, so training stopped after Epoch 2 and Epoch 1 was kept. Falling training loss with rising validation loss is consistent with early overfitting. The macro-F1 difference is only 0.17 points from one run, so it is weak evidence that Epoch 1 is better in general.

**Why 64 tokens?** The longest training tweet uses 63 tokens. A limit of 32 would cut 29.48% of tweets, and 64 cuts none. Longer customer messages can exceed it, so the API reports when that happens.

<details>
<summary><strong>From Arabic text to a prediction</strong></summary>

The WordPiece tokenizer splits text into known subwords. This is the recorded output for one message:

| Text | النت | مش | شغال | من | امبارح |
|---|---|---|---|---|---|
| Subwords | `النت` | `مش` | `شغ` then `##ال` | `من` | `ام` then `##بار` then `##ح` |
| Input IDs | 6014 | 2096 | 9007, 1901 | 1908 | 2112, 2067, 1032 |

1. **Special tokens.** `[CLS]` and `[SEP]` are added, giving 10 tokens.
2. **Padding.** Shorter messages are padded to the longest in the batch. The attention mask is 1 for real tokens and 0 for padding, so padding is ignored.
3. **Encoder.** Twelve self-attention layers update each token using the others. This lets the model represent `كويسة` ("good") differently after `مش` ("not").
4. **Classification head.** The pooled `[CLS]` representation goes through a linear layer that returns three logits.
5. **Softmax and loss.** Logits *z* become probabilities, and training minimizes the negative log probability of the gold class *y*:

```math
p_k = \frac{e^{z_k}}{\sum_{j=1}^{3} e^{z_j}}, \qquad \mathcal{L} = -\log p_y
```

The token length percentiles in training are 27 (median), 41 (95th), 47 (99th) and 63 (maximum), including special tokens.

</details>

<details>
<summary><strong>One training batch, step by step</strong></summary>

Simplified from [`camelbert_batch2.py`](scripts/camelbert_batch2.py):

```python
for batch in train_loader:                             # 1. 16 tweets, padded together
    batch = move_to_gpu(batch)                         # 2. device transfer
    optimizer.zero_grad(set_to_none=True)              # 3. clear old gradients
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(**batch).loss                     # 4-5. forward pass and loss
    if not torch.isfinite(loss):
        raise FloatingPointError                       #      fail early
    scaler.scale(loss).backward()                      # 6. backward pass, scaled loss
    scaler.unscale_(optimizer)                         # 7. restore true gradient size
    clip_grad_norm_(model.parameters(), max_norm=1.0)  #    then clip
    old_scale = scaler.get_scale()
    scaler.step(optimizer)                             # 8. update, or skip on overflow
    scaler.update()
    if scaler.get_scale() >= old_scale:
        scheduler.step()                               # 9. only after a real update
    else:
        skipped += 1
    total_loss += loss.detach() * batch_size           # 10. weighted by batch size
```

- **Why scale the loss?** FP16 can round very small gradients to zero. Scaling keeps them representable. They are unscaled before clipping so that 1.0 refers to the true norm.
- **Skipped updates.** If scaled gradients overflow, the scaler skips the weight update and lowers its scale. This happened once in Epoch 1 and never in Epoch 2. The learning-rate schedule does not advance on a skipped update.
- **Gradient accumulation** is not used. Each batch gives one attempted update.
- **Validation** runs with `eval()` and `inference_mode()`, so dropout is off and no gradients are stored. The code also checks that row order matches the gold labels.

</details>

<details>
<summary><strong>Checkpoints, resuming and label mapping</strong></summary>

- **Run identity.** The folder name `6f08118018d0` is a hash of the settings and the exact training and validation data. Changing either creates a new folder.
- **Resuming.** Each completed epoch saves the model and tokenizer. An unfinished run also saves optimizer, scheduler and scaler state. The record that marks an epoch complete is written to a temporary name and then renamed, so an interruption does not leave a half-written one.
- **Export.** Weights are saved as Safetensors with the tokenizer and config, 416.89 MB in total.
- **Label order.** This project uses negative, neutral, positive. The reference model uses positive, negative, neutral. Its outputs were mapped by label name before scoring. Comparing raw indices would have given wrong metrics without any error.
- **Loading check.** The analyzer refuses to start if the saved label order is not the expected one.

</details>

## Evaluation method

**Macro-F1 is the primary metric** because it gives each class equal weight. A model that always predicts neutral would score 50.21% accuracy on validation but only 22.28% macro-F1.

```math
F1_c = \frac{2 \, P_c \, R_c}{P_c + R_c}, \qquad \text{Macro-F1} = \frac{1}{3}\sum_{c} F1_c
```

| Metric | Question it answers | Watch for |
|---|---|---|
| Accuracy | How many messages are right? | Dominated by the largest class |
| Precision | When it predicts a class, how often is it right? | Can look good with few predictions |
| Recall | How many messages of a class does it find? | Can look good by over-predicting |
| Macro-F1 | Is it balanced across classes? | Unstable when one class is tiny |
| Weighted F1 | F1 averaged by class size | Hides weak small classes |
| Balanced accuracy | Average recall over classes | Ignores precision |

**Negative recall** is reported because missing an unhappy customer can cost more than checking a neutral one. It does not measure complaint detection. That needs labelled complaints.

**One test run.** Repeatedly checking the test set while tuning would turn it into a second validation set. Here it was scored once, after both models were fixed.

<details>
<summary><strong>How the paired bootstrap works, and what it leaves out</strong></summary>

1. Draw 2,110 test tweets at random with replacement.
2. Score both models on the **same** drawn tweets and record the macro-F1 difference.
3. Repeat 1,000 times.
4. Take the 2.5th and 97.5th percentiles of the differences.

For the Egyptian interval, the draw is 479 tweets from the Egyptian rows only.

**Why paired?** Some tweets are hard for both models. Scoring both on the same draw removes much of that shared difficulty, so the interval describes the difference between them.

**What the intervals leave out**

- **Training randomness.** Each model was trained once, with seed 42. Another seed would give a different checkpoint.
- **The split and the selection step.** Both were fixed before the bootstrap.
- **Related tweets.** The method treats tweets as independent. Retweets and shared topics can make the true uncertainty larger.
- **Other domains.** Nothing here measures customer conversations.

</details>

## Error analysis and trade-offs

All results in this section are on validation. The test run saved only accuracy, macro-F1 and negative recall.

![Validation confusion matrices. The reference model has 824 correct tweets and the fine-tuned model has 918. The fine-tuned model gets 478 neutral tweets right against 337, and 121 positive tweets against 157.](docs/figures/transformer-matrices.png)

**Fine-tuned against reference.** The fine-tuned model got 94 more tweets right, almost all from the neutral class:

| Gold class | Support | Reference correct | Fine-tuned correct | Change | Reference F1 | Fine-tuned F1 |
|---|---:|---:|---:|---:|---:|---:|
| Negative | 402 | 330 | 319 | −11 | 73.83% | 77.52% |
| Neutral | 600 | 337 | 478 | **+141** | 66.67% | 79.67% |
| Positive | 193 | 157 | 121 | −36 | 64.74% | 65.94% |

All three F1 scores improved even though two classes lost recall. The reference model over-predicts negative and positive, so its recall is high and its precision is low.

![Precision and recall by class for three models. The reference leads on negative and positive recall. The fine-tuned model leads on neutral recall and on negative and positive precision.](docs/figures/class-tradeoffs.png)

**What this means for a support team**

| Error | Reference | Fine-tuned | Likely effect |
|---|---:|---:|---|
| Negative read as positive | 22 | 19 | Most serious: an unhappy customer looks satisfied |
| Negative read as neutral | 50 | 64 | The case may lose priority |
| Neutral read as negative | 150 | 88 | Agents spend time on false alarms |
| Positive read as neutral | 24 | 58 | Mostly affects satisfaction reports |

If catching every negative message mattered most, the reference model's 82.09% negative recall would beat the fine-tuned 79.35%, at the price of 62 more false alarms from neutral tweets. The right choice depends on what each error costs.

<details>
<summary><strong>Where the fine-tuned model still fails</strong></summary>

- **Neutral is the hard boundary.** Of 277 errors, 244 (88.1%) have neutral as the gold or predicted label.
- **The models fail differently.** The fine-tuned model alone was right on 193 tweets, and the reference alone on 99. Both were right on 725 and both wrong on 178.
- **Those 178 shared errors** are a good place to look for ambiguous labels or missing context.

**Not done yet.** Twenty errors were sampled for manual review, and none has been annotated. Sarcasm, negation, reported speech and ambiguous labels are possible causes. They are hypotheses until the messages are read.

</details>

<details>
<summary><strong>Egyptian Arabic and sarcasm, with sample sizes</strong></summary>

![Accuracy and macro-F1 of the balanced baseline by subgroup. Sarcastic tweets have 77.60% accuracy and 43.55% macro-F1.](docs/figures/subgroups.png)

Balanced logistic regression on validation:

| Group | Negative / neutral / positive | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| All | 402 / 600 / 193 | 70.38% | 67.27% |
| Egyptian | 131 / 73 / 58 | 69.47% | 65.92% |
| MSA | 218 / 478 / 110 | 72.95% | 66.59% |
| Sarcastic | 174 / 16 / 2 | 77.60% | 43.55% |
| Non-sarcastic | 228 / 584 / 191 | 68.99% | 65.12% |
| Egyptian sarcastic | 83 / 8 / 1 | 80.43% | 49.98% |

**Egyptian.** Half of the Egyptian tweets are negative, against about a quarter of MSA tweets. Scores across dialects therefore compare different class mixes as well as different language.

**Sarcasm.** Accuracy looks high because 174 of 192 sarcastic tweets are negative. Always predicting negative would reach 90.63%, above the fine-tuned model's 80.73%. Macro-F1 shows the weakness, but it is also unstable: one third of it depends on two positive tweets.

[Subgroup scores](results/subgroup_metrics.csv) · [Subgroup counts](results/subgroup_support.csv)

</details>

## Intent classification and synthetic data

> [!WARNING]
> The intent classifier scored 100% on validation and got 4 of 10 newly phrased messages right. The validation design was flawed, and the 100% should not be quoted as model quality.

No labelled Egyptian support messages were available, so [600 messages were generated](src/cx/intent_data.py): 5 intents × 6 templates × 5 topics × 4 prefixes. The intents are complaint, billing, technical issue, cancellation and inquiry. The split kept templates apart, and exact and normalized duplicates were checked.

| Evaluation | Correct |
|---|---:|
| Classifier on synthetic validation, unseen templates | **100 / 100** |
| Simple rule that looks up the topic phrase | **100 / 100** |
| Classifier on newly phrased messages | **4 / 10** |

**What went wrong.** The templates were held out but the topics were not. All 25 topic phrases appear in training, and each belongs to one intent. `الراوتر` ("the router") always means a technical issue, so the task can be solved without understanding the request. This is *shortcut learning*: a rule that works on the test data but not on the real problem.

**The lesson.** Removing duplicates is not enough when data comes from a generator. Every reused part of the generator can leak, so each one has to be held out.

<details>
<summary><strong>The ten new messages</strong></summary>

| Message | Expected | Predicted | Score |
|---|---|---|---:|
| كل ما أكلمكم محدش بيرد عليا | complaint | technical_issue | 0.30 |
| الموظف قفل السكة في وشي | complaint | technical_issue | 0.31 |
| انتوا خصمتوا مني فلوس ليه | billing | complaint | 0.24 |
| دفعت الفاتورة ولسه ظاهر إني مدفعتش | billing | **billing** | 0.43 |
| الواي فاي واقع من الصبح | technical_issue | complaint | 0.36 |
| الموبايل مش لاقط شبكة خالص | technical_issue | **technical_issue** | 0.45 |
| اقفلولي الخدمة دي نهائي | cancellation | **cancellation** | 0.36 |
| مش محتاج الباقة دي تاني شيلوها | cancellation | billing | 0.26 |
| عندكم فرع في مدينة نصر | inquiry | billing | 0.34 |
| إيه أحدث عروض الخطوط الجديدة | inquiry | **inquiry** | 0.57 |

None of these messages contains a topic phrase from the generator. Both complaints were missed. Ten messages written by the author can reveal a problem but cannot estimate accuracy. [Recorded predictions](results/intent_challenge.csv)

</details>

<details>
<summary><strong>Reproduce the shortcut without training a model</strong></summary>

The rule gets the intent of all 600 generated messages right, so every template-only split has the same flaw. That includes the 100-message synthetic test split, which has not been scored.

```python
from src.cx.intent_data import generate_intent_data

df = generate_intent_data()
rules = df.set_index("topic")["intent"].to_dict()

def lookup(text):
    hits = {intent for topic, intent in rules.items() if topic in text}
    return hits.pop() if len(hits) == 1 else "unknown"

print((df["text"].map(lookup) == df["intent"]).sum(), "of", len(df))  # 600 of 600
```

This shows that the shortcut is enough to solve the task. It does not prove that the classifier uses only that shortcut.

</details>

<details>
<summary><strong>Generator, human review and a stronger evaluation</strong></summary>

- **Generator.** A template such as `عايز أستفسر عن {item}` is filled with a topic and an optional polite prefix such as `لو سمحت`. Each intent has 120 messages.
- **Split.** Per intent, 4 templates for training, 1 for validation and 1 for test, giving 400, 100 and 100 messages.
- **Model.** The same TF-IDF and LR pipeline without class weights, 1,855 features, 0.03 MB.
- **Review.** An AI-assisted review of 100 messages, covering all 30 templates, was confirmed by a human. It marked 92 as natural and 13 as ambiguous and changed no labels. It checks whether the text is plausible, not whether the model works.

![Synthetic validation confusion matrix with 20 correct predictions for each of the five intents.](docs/figures/intent-matrix.png)

This matrix has no errors, which here is a warning sign about the split.

**A stronger evaluation would**

1. Hold out topics as well as templates.
2. Include topics shared by several intents, such as a complaint about a bill.
3. Use Egyptian messages written by people who have not seen the generator.
4. Include unknown, mixed and ambiguous requests.
5. Compare against the lookup rule and require the model to beat it.

</details>

## Named entity recognition

Entities come from two sources in [`ner.py`](src/cx/ner.py):

| Source | Types | Why |
|---|---|---|
| [CAMeLBERT-DA NER](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-ner), used as published | PERS, LOC, ORG, MISC | Names and places need context |
| Regex rules | PHONE, ORDER | Identifiers have a fixed format |

If a model span overlaps a rule match, the rule wins. Offsets start at zero and exclude the end, so `text[start:end]` returns the entity.

Rule behaviour, checked by running the code without the NER model:

| Message | Rule output | |
|---|---|---|
| رقمي ٠١٢٢٢٢٢٢٢٢٢ | PHONE `٠١٢٢٢٢٢٢٢٢٢` | Arabic digits work |
| order #EG12345 | ORDER `EG12345` | Letter prefixes work |
| الفاتورة 4500 جنيه | None | A price alone is ignored |
| طلب 2000 جنيه تعويض | ORDER `2000` | **False positive**, an amount after `طلب` |
| رقمي 010 0000 0000 | None | **Missed**, spaces in the number |
| طلب رقم 01000000000 | PHONE and ORDER | **Duplicate**, two rules match the same digits |

> [!CAUTION]
> Do not use this as the only way to find or redact personal data. It can miss landlines, spaced numbers, national IDs, addresses and unusual names.

**Quality is not measured yet.** Fifty synthetic messages and a [scoring script](scripts/camelbert_batch3.py) are ready, but the human labels have not been written.

<details>
<summary><strong>Aggregation, revision pinning and the planned evaluation</strong></summary>

- **Token classification.** The model labels each subword. The pipeline's `simple` strategy joins neighbouring subwords with the same entity type into one span.
- **Pinned weights.** The NER model loads from a fixed commit, an automated [Safetensors conversion](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-ner/commit/ffc8ae4ccbc951047dac526147cb0ffb4a10373c), because the older checkpoint format failed to load locally. Pinning also stops an upstream change from altering results. Set `CX_NER_MODEL` to use a local copy.
- **Domain.** The model card says it was fine-tuned on ANERcorp, which is not customer-service text.
- **Overlap rule.** Precedence applies between a model span and a rule match. Two rule matches are not compared with each other, which causes the duplicate above.

**Exact-span evaluation.** A prediction counts only if its type, start and end all match the human label:

```math
P = \frac{TP}{TP+FP}, \qquad R = \frac{TP}{TP+FN}, \qquad F1 = \frac{2TP}{2TP+FP+FN}
```

The script reports these overall, by type, and separately for model and rule entities. Fifty synthetic messages would be a diagnostic, not proof of real-world quality.

</details>

## API and inference

[`api/main.py`](api/main.py) loads all models once at startup and serves two endpoints.

**`GET /health`** returns `{"status": "ready"}`. It answers only after the models have loaded, but it does not run a prediction.

**`POST /analyze`** takes `{"text": "..."}` with 1 to 500 characters. This response was recorded in a local HTTP run with the trained models:

```json
{
  "sentiment": {"label": "neutral", "score": 0.8233227133750916},
  "intent": {"label": "complaint", "score": 0.3184946365264252},
  "entities": [
    {"type": "ORDER", "text": "٤٨٣٩٢١", "start": 8, "end": 14},
    {"type": "LOC", "text": "القاهرة", "start": 24, "end": 31}
  ],
  "sentiment_truncated": false,
  "latency_ms": 1301.03
}
```

| Field | Meaning |
|---|---|
| `score` | Highest class probability. It is **not calibrated**, so 0.82 does not mean 82% correct |
| `start`, `end` | Character positions in the original message |
| `sentiment_truncated` | `true` if the message exceeded 64 tokens and sentiment used only the first part |
| `latency_ms` | Time inside `analyze()`, without HTTP or model loading |

**About the timing.** 1,301.03 ms is one observation, not an average or a percentile. In a separate command-line run, the first message took 1,460.02 ms and the second, this same text, took 68.10 ms. That pattern suggests first-call overhead. Latency under load has not been measured.

**About the low intent score.** With five classes, 0.32 is only a little above the 0.20 of an even split. The API still returns a label because no threshold is implemented. A future version could return "unknown" and send the message to a person, after the scores are calibrated on real data.

<details open>
<summary><strong>Request examples</strong></summary>

PowerShell. Sending UTF-8 bytes avoids corrupted Arabic in Windows PowerShell 5.1:

```powershell
$body = @{ text = "طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/analyze" -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) | ConvertTo-Json -Depth 5
```

curl, in Bash:

```bash
curl -s http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة"}'
```

Python, with `httpx` from the dev dependencies:

```python
import httpx

r = httpx.post(
    "http://127.0.0.1:8000/analyze",
    json={"text": "طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة"},
    timeout=30,
)
r.raise_for_status()
print(r.json())
```

Swagger UI is at `http://127.0.0.1:8000/docs`.

</details>

<details>
<summary><strong>Validation, errors and concurrency</strong></summary>

| Situation | Behaviour |
|---|---|
| Missing, blank or over 500 characters | `422` from Pydantic |
| Model files missing at startup | `FileNotFoundError`, and the API does not start |
| Unexpected label order in the sentiment model | `ValueError`, and the API does not start |
| Unexpected NER label or offset | Unhandled error, returned as `500` |

- **Text is not trimmed** during validation, so offsets still match what the client sent.
- **Preprocessing is shared.** Training and inference import the same functions, which avoids training-serving differences.
- **Concurrency.** The endpoint is a normal `def`, so FastAPI runs it in a worker thread. There is no batching or queue, and parallel requests have not been tested.
- **Not included.** There is no authentication, rate limiting or structured logging. The documented command binds to `127.0.0.1` for local use.

</details>

## Testing

```bash
uv run python -m pytest -q
# 27 passed
```

The tests need no model files and no dataset, so they run on a fresh clone.

| Level | What was checked | Status |
|---|---|---|
| Unit tests, preprocessing | [22 cases](tests/test_preprocess.py): spelling, diacritics, tatweel, emojis, links, negation, empty and invalid input, idempotency | Passing |
| Unit tests, entity rules | [3 tests](tests/test_cx_session3.py): mobile numbers, order IDs against prices, rules overriding the model | Passing |
| API routing | 2 tests with a **fake** analyzer: 422 responses, health, correct offsets | Passing |
| Real-model smoke test | Both endpoints returned 200 in one [local run](docs/session_3_local.md) | Done manually |
| Leakage checks | Assertions in the notebooks for overlap across splits | Passed when run |
| Model quality | Validation and one held-out test for sentiment | [Reported above](#key-results) |
| Load and latency | – | Not done |

Passing tests show that the code behaves as designed. They say nothing about prediction quality. There is no CI pipeline, and coverage has not been measured.

## Installation and reproducibility

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). These commands work in PowerShell and Bash:

```bash
git clone https://github.com/MahmoudAmgad88/arabic-cx-analyzer.git
cd arabic-cx-analyzer
uv sync --locked --python 3.12
uv run python -m pytest -q
```

Trained models and datasets are not in Git. To run the analyzer you need to create them:

| Local path | Created by |
|---|---|
| `data/raw/synthetic_intent.csv` | Step 1 |
| `data/processed/*.parquet` | Step 2 |
| `models/sentiment_baseline.joblib`, `models/intent_baseline.joblib` | Step 2 |
| `models/sentiment_camelbert/` | Step 3 |
| NER weights in the Hugging Face cache | Downloaded on first analyzer start |

<details>
<summary><strong>Step 1. Generate the intent data and review a sample</strong></summary>

```bash
uv run python -m src.cx.intent_data
uv run python -m src.cx.intent_review
```

The second command writes 100 rows to `data/raw/intent_manual_review.csv` and stops if the file already exists. Fill in `human_intent`, `natural` (0 or 1), `ambiguous` (0 or 1) and, if useful, `suggested_correction`. Keep the message IDs. Save it as UTF-8 under the name the notebook expects: `data/raw/intent_manual_review_Human_Confirmed.csv`.

To rerun the model without a review, load the generated CSV, set `intent_df["final_intent"] = intent_df["intent"]` and skip the cells that use the review columns.

</details>

<details>
<summary><strong>Step 2. Train the baselines</strong></summary>

Open [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) with the project's `.venv` kernel. It downloads ArSarcasm, cleans and splits it, and trains both classical pipelines.

> [!WARNING]
> Do not use **Run All** without checking these cells:
> - The last code cell writes an old summary into `README.md`. Skip it.
> - The cell that saves the intent model sets `PROJECT_ROOT` to `D:\arabic-cx-analyzer`. Remove that line on other machines.
> - If NumPy warns about shuffling an Arrow string array, use `group["template_id"].unique().to_numpy(copy=True)` and check the split sizes again.

</details>

<details>
<summary><strong>Step 3. Fine-tune CAMeLBERT in Google Colab</strong></summary>

1. Open [`notebooks/02_finetune_colab.ipynb`](notebooks/02_finetune_colab.ipynb) on a GPU runtime.
2. Upload [`camelbert_batch2.py`](scripts/camelbert_batch2.py) and [`camelbert_batch3.py`](scripts/camelbert_batch3.py) to `/content/`.
3. When asked, upload `train.parquet` and `validation.parquet` from `data/processed/`. Do not upload the test file.
4. Run the cells in order. Checkpoints are saved to `MyDrive/Arabic_CX/session_2/`.
5. In the export cell, set `MODEL_PATH = BEST_DIR` to export your own best epoch.
6. Extract the ZIP so that `config.json` is directly inside `models/sentiment_camelbert/`.

The review and annotation prompts can be paused with `q`.

</details>

### Run the analyzer

With the model files in place:

```bash
uv run python -m src.cx.predict
uv run python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Load only model files you created or trust. Joblib files can run code when opened.

> [!CAUTION]
> [`scripts/final_test_eval.py`](scripts/final_test_eval.py) is the record of a completed one-time evaluation. It stops if `results/final_test.csv` exists. Do not delete that file to re-score the test set while tuning.

<details>
<summary><strong>Environment differences and known reproducibility gaps</strong></summary>

| | Fine-tuning in Colab | Local lockfile |
|---|---|---|
| Python | 3.13.18 | 3.12 in the documented setup |
| PyTorch | 2.14.1 | 2.16.0 |
| Transformers | 5.24.1 | 5.27.1 |
| scikit-learn | Not recorded | 1.10.0 |

- Seeds are set, but deterministic GPU operations were not enforced. A rerun may give slightly different scores.
- The dataset and the base CAMeLBERT revision are not pinned. The NER revision is.
- The bootstrap intervals were printed to the console and are not in a committed file.
- The charts can be redrawn from committed aggregates with `uv run python docs/figures/make_figures.py`.

</details>

## Project structure

```text
arabic-cx-analyzer/
├── api/main.py                    FastAPI app and input validation
├── src/cx/
│   ├── preprocess.py              Light and TF-IDF text cleaning
│   ├── baseline.py                TF-IDF + logistic regression pipeline
│   ├── intent_data.py             Synthetic intent generator
│   ├── intent_review.py           Sample 100 messages for human review
│   ├── ner.py                     Rules and overlap handling
│   └── predict.py                 Analyzer that combines the three tasks
├── notebooks/
│   ├── 01_eda.ipynb               Audit, cleaning, baselines, intent experiment
│   └── 02_finetune_colab.ipynb    Tokenization, fine-tuning, model comparison
├── scripts/
│   ├── camelbert_batch2.py        Training loop, checkpoints, validation
│   ├── camelbert_batch3.py        Error review and NER annotation tools
│   └── final_test_eval.py         One-time held-out evaluation
├── results/                       Aggregate metrics and run records
├── tests/                         27 automated tests
├── docs/                          Session reports and figures
├── pyproject.toml                 Dependencies
└── uv.lock                        Exact versions
```

| Start here | For |
|---|---|
| [`src/cx/predict.py`](src/cx/predict.py) | How the three tasks fit together |
| [`scripts/camelbert_batch2.py`](scripts/camelbert_batch2.py) | The training loop |
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Data quality and leakage checks |
| [`results/`](results/) | The numbers behind this page |

Local only, ignored by Git: `data/raw/`, `data/processed/`, `models/`.

## Engineering decisions

| Engineering decision | Selected approach | Rationale | Trade-off |
|---|---|---|---|
| Baseline features | Character TF-IDF, 3 to 5 | Handles spelling variants and affixes | Little context or word order |
| Baseline classifier | Logistic regression | Fast, small, gives probabilities | Linear decision boundary |
| Class weighting | Balanced for sentiment LR | +4.93 points validation macro-F1 | 29 more negative tweets read as positive |
| Pretrained model | CAMeLBERT-DA | Pretrained on dialectal Arabic | 416.89 MB against 2.93 MB |
| Preprocessing | One function per model family | Sparse and contextual models need different input | Two paths to maintain |
| Primary metric | Macro-F1 | Classes are imbalanced | Unstable on tiny groups |
| Padding | Dynamic, multiple of 8 | Less wasted computation | Batch shapes vary |
| Sequence length | 64 tokens | Cuts no training tweet | Longer messages are truncated |
| Early stopping | Patience 1 | Validation loss rose in Epoch 2 | May stop too soon |
| Uncertainty | Paired bootstrap | Same tweets for both models | Ignores training randomness |
| Entities | NER model plus rules | Identifiers have fixed formats | Rules miss new formats |
| Serving | FastAPI | Typed validation and built-in docs | No production features yet |
| Hardware | CPU inference | Runs on an ordinary laptop | Latency not benchmarked |
| Label checks | Human confirmation of 100 messages | Catches unnatural generated text | Does not validate the model |
| Intent data | Synthetic messages | No labelled data was available | Created a topic shortcut |
| Task design | Separate sentiment and intent models | Different data, errors and owners | No shared learning, two models to run |

## Limitations and maturity

| Component | Implemented | Evaluated | Smoke-tested | Still pending |
|---|:---:|---|:---:|---|
| Sentiment | ✓ | Validation and held-out test | ✓ | Real conversations, calibration |
| Intent | ✓ | Synthetic validation, 10 new messages | ✓ | Independent test, unknown class |
| Entities | ✓ | Rule unit tests only | ✓ | Human-labelled precision and recall |
| API | ✓ | Routing tests | ✓ | Latency, load, security |

This is a local prototype. It has no containers, CI/CD, monitoring or deployment.

**Main risks before real use**

- **Domain shift.** Tweets are public and short. Support conversations have several turns, two speakers and company-specific terms.
- **Intent.** The current classifier should not route real cases.
- **Overconfident use of scores.** They are uncalibrated, and the system always returns one of the five intents.
- **Privacy.** Messages can contain names, numbers and account details. The entity rules do not provide safe redaction.
- **Sarcasm.** Quality on sarcastic tweets is weak, and there are too few positive examples to measure it well.

<details>
<summary><strong>More gaps between this prototype and a contact-centre system</strong></summary>

| Area | Gap |
|---|---|
| Egyptian varieties | The dataset has one "egypt" label, with no regional or social variation |
| Mixed language | Arabic-English and Arabizi messages were not evaluated |
| Speech | Transcription errors would reach every task, and speakers would need to be separated first |
| Long conversations | A 64-token, single-message model cannot follow a multi-turn case |
| Drift | New products and offers change vocabulary, and nothing detects this |
| Scale | Throughput, memory use and parallel requests are unmeasured |

**Conceptual future architecture. None of this exists in the repository** except the analysis step, and that would need the validation described above.

```mermaid
flowchart TD
    CALL["Calls"] -.-> ASR["Speech to text<br/>and speaker separation"]
    CHAT["Chat and social"] -.-> RED["Privacy redaction"]
    ASR -.-> RED
    RED -.-> CX["Sentiment, intent, entities"]
    CX -.-> GATE{"Calibrated<br/>confidence"}
    GATE -.->|high| ROUTE["Suggested routing"]
    GATE -.->|low or unknown| HUMAN["Human review"]
    HUMAN -.-> LABEL["New labelled data"]
    ROUTE -.-> MON["Quality and drift monitoring"]

    classDef exists fill:#0A6F63,stroke:#0A6F63,color:#FFFFFF
    classDef future fill:#DCE6F2,stroke:#52667F,color:#172F47,stroke-dasharray: 5 4
    class CX exists
    class CALL,ASR,CHAT,RED,GATE,ROUTE,HUMAN,LABEL,MON future
```

</details>

## Roadmap

Everything here is **planned**. The order reflects what would reduce the most uncertainty first.

| Priority | Work | Done when |
|:---:|---|---|
| 1 | Independent intent validation | Egyptian messages from several writers are scored, with unseen topics and an unknown class |
| 1 | NER evaluation | The 50 messages are human-labelled and exact-span F1 is reported by type |
| 1 | Error analysis | The 20 sampled errors are annotated with evidence |
| 2 | Real Egyptian conversations | Consented, anonymized messages are scored without retraining |
| 2 | Calibration, abstention and human review | Reliability is measured and a threshold is chosen from error costs |
| 2 | Training variability | Results over several seeds are reported |
| 3 | API benchmark | Warm median and P95 latency are measured under realistic load |
| 3 | Containerization and CI/CD | Tests run on every push and the image starts from a clean machine |
| 4 | Monitoring, drift detection, batch analytics, speech-to-text | The quality work above is complete |

## References and licenses

**Papers**

- Abu Farha, I. and Magdy, W. (2020). [From Arabic Sentiment Analysis to Sarcasm Detection: The ArSarcasm Dataset](https://aclanthology.org/2020.osact-1.5/). OSACT 4, pp. 32–39.
- Inoue, G., Alhafni, B., Baimukan, N., Bouamor, H. and Habash, N. (2021). [The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models](https://arxiv.org/abs/2103.06678). WANLP 2021.

**Data and models**

| Resource | License on its page |
|---|---|
| [ArSarcasm](https://github.com/iabufarha/ArSarcasm), also on [Hugging Face](https://huggingface.co/datasets/iabufarha/ar_sarcasm) | MIT |
| [CAMeLBERT-DA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da), base model | Apache-2.0 |
| [CAMeLBERT-DA sentiment](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment), reference | Apache-2.0 |
| [CAMeLBERT-DA NER](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da-ner) | Apache-2.0 |

**Project records.** [Validation report](docs/session_2_validation.md) · [Local API smoke test](docs/session_3_local.md) · [Baseline metadata](results/baseline_metadata.json) · [Intent metadata](results/intent_metadata.json) · [Training history](results/session_2/6f08118018d0/history.csv)

**Documentation.** [PyTorch mixed precision](https://docs.pytorch.org/docs/stable/amp.html) · [Transformers](https://huggingface.co/docs/transformers) · [scikit-learn](https://scikit-learn.org/stable/) · [FastAPI](https://fastapi.tiangolo.com/) · [uv](https://docs.astral.sh/uv/)

Thanks to the ArSarcasm authors and the CAMeL Lab for publishing their data and models. This repository does not include a license file, so no reuse terms are stated for its own code.

[Back to top](#arabic-cx-analyzer)
