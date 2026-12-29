# Local FastAPI smoke test

A local Uvicorn run with the trained models returned HTTP 200 for `GET /health` and one Arabic `POST /analyze` request. The response included sentiment, intent and entity fields. This verifies the HTTP path for one input. Prediction quality and service throughput require separate evaluation.

Run from the repository root with the locked environment and trusted local model artifacts.

1. Copy the trained Epoch 1 config, tokenizer files and model.safetensors to models/sentiment_camelbert/. The config should sit directly inside the folder.
2. Confirm that models/intent_baseline.joblib is your trusted, locally trained scikit-learn pipeline. Preserve your existing scikit-learn environment.
3. Use the following PowerShell commands from the repository root.

~~~powershell
uv sync --locked
uv run python -m pytest -q tests/test_cx_session3.py
uv run python -m src.cx.predict
uv run python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
~~~

The first inference downloads the CAMeLBERT DA NER model through Hugging Face. To use a previously saved local NER directory, set the CX_NER_MODEL environment variable to its path. The smoke test uses two messages. In the second example the order ID should be ٤٨٣٩٢١. Predictions depend on the weights. Visit http://127.0.0.1:8000/docs to try POST /analyze with a synthetic message.

~~~json
{"text":"طلب رقم ٤٨٣٩٢١ اتأخر في القاهرة"}
~~~

The GET /health route becomes available after the three models load. The included tests use a fake analyzer for HTTP routing and check the real regex and overlap code. The local CLI and HTTP example exercise the trained models. Keep raw responses containing personal information private.

### Design decisions

- The API loads models once per process. The command runs one worker on CPU.
- Sentiment uses light_preprocess with the training limit of 64 tokens. A response flag reports truncation. Intent uses the saved pipeline on original input. NER uses the original string for character offsets. Character positions start at zero, excluding the end index.
- Scores are uncalibrated probabilities. Latency measures the analysis function after model loading, excluding HTTP transport.
- Input is limited to 500 characters for this demo. Entity extraction can miss unfamiliar formats and is unsuitable as the only redaction mechanism.
- Containerization, CI and the batch report remain future work. Review and NER annotation can resume independently.
