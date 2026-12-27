# arabic-cx-analyzer
Arabic customer experience analytics for Egyptian dialect messages using machine learning, PyTorch, CAMeLBERT, FastAPI and PySpark.



# Initialize the project if pyproject.toml doesn't exist
uv init --bare --python 3.12

# Create the virtual environment
uv venv --python 3.12

# Activate the environment
.\.venv\Scripts\Activate.ps1

# Add core dependencies
uv add pandas numpy scikit-learn datasets matplotlib seaborn

# Add development dependencies
uv add --dev ipykernel pytest ruff

# Synchronize the environment
uv sync

# Verify the installation

uv run python --version

uv tree --depth 1

uv run pytest --version

uv run ruff --version

# Expected project additions
| File | Purpose |
|---|---|
| `pyproject.toml` | Project configuration and dependencies |
| `uv.lock` | Exact dependency versions for reproducibility |
| `.venv/` | Isolated virtual environment |
| `.python-version` | Python version pin, if generated |


# For our Arabic CX project, we'll follow the uv workflow throughout development, including Docker and CI/CD.
- uv add — Add dependencies.
- uv add --dev — Add development dependencies.
- uv sync — Synchronize the environment.
- uv run — Execute scripts and tests.
- uv remove — Remove dependencies.\n
<!-- SESSION1_START -->

## Arabic CX Analyzer

A personal ML engineering project for analyzing Arabic
customer messages, with a focus on Egyptian Arabic.

### Session 1 — Classical ML baselines

- Arabic text preprocessing with 22 passing unit tests.
- ArSarcasm sentiment classification.
- Character-level TF-IDF and Logistic Regression.
- Class-weight comparison and subgroup evaluation.
- Synthetic Egyptian Arabic intent classification.
- Template-disjoint intent evaluation.
- AI-assisted review of 100 synthetic messages with human confirmation.

### Validation results

| Experiment | Accuracy | Macro-F1 |
|---|---:|---:|
| Default Sentiment LR | 70.13% | 62.34% |
| Balanced Sentiment LR | 70.38% | 67.27% |
| Egyptian Sentiment | 69.47% | 65.92% |
| Sarcastic Sentiment | 77.60% | 43.55% |
| Synthetic Intent LR | 100.00% | 100.00% |

### Limitations

- Sentiment data consists of tweets rather than contact-centre transcripts.
- Intent data consists of 600 synthetic messages.
- Shared topic vocabulary may inflate synthetic evaluation scores.
- The intent classifier uses a closed set of five classes.
- Model probabilities have not been calibrated.
- Small subgroup sizes limit interpretation.
- Test sets are reserved for final evaluation.

<!-- SESSION1_END -->
