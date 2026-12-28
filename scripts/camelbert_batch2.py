"""Arabic CX Analyzer | Run once with %run -i /content/camelbert_batch2.py after Cell 13."""
# %% 14 | Connect Drive and identify the experiment
from pathlib import Path
import json, hashlib, math, time, os
import numpy as np
import pandas as pd
import torch
from google.colab import drive
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import get_linear_schedule_with_warmup, AutoModelForSequenceClassification
from tqdm.auto import tqdm

assert torch.cuda.is_available() and next(model.parameters()).is_cuda, "Run Cells 1–13 on a GPU."
assert (len(train_df), len(val_df), len(train_loader), len(val_loader)) == (6770, 1195, 424, 75)
assert val_df.dialect.eq("egypt").sum() == 262
assert label2id == {"negative": 0, "neutral": 1, "positive": 2}
assert isinstance(val_loader.sampler, torch.utils.data.SequentialSampler)
drive.mount("/content/drive")
EPOCHS, PATIENCE, LR = 3, 1, 2e-5
STEPS = len(train_loader) * EPOCHS
WARMUP = round(STEPS * 0.10)
params = dict(base=MODEL_NAME, seed=SEED, max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
              epochs=EPOCHS, patience=PATIENCE, lr=LR, decay=0.01, warmup=WARMUP,
              labels=label2id, loss="unweighted cross entropy", precision="fp16", version=1)
digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode())
for frame in (train_df, val_df):
    digest.update(frame[[TEXT_COLUMN, "label", "dialect", "sarcasm"]].to_csv(index=False).encode())
RUN = Path("/content/drive/MyDrive/Arabic_CX/session_2") / digest.hexdigest()[:12]
RUN.mkdir(exist_ok=True, parents=True)
(RUN / "settings.json").write_text(json.dumps(params, indent=2))
print("Experiment folder", RUN)
print(f"Up to {STEPS} updates, {WARMUP} warmup steps. Resume after the last completed epoch.")

# %% 15 | Restore the last complete epoch and configure AdamW
def save_json(path, obj):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(temp, path)

history = []
for epoch_number in range(1, EPOCHS + 1):
    marker = RUN / f"epoch_{epoch_number}" / "complete.json"
    if not marker.is_file():
        break
    history.append(json.loads(marker.read_text()))
finished = bool(history and history[-1]["finished"])
if history:
    last_dir = RUN / f"epoch_{len(history)}"
    print("Completed epochs on Drive", len(history))
    model = AutoModelForSequenceClassification.from_pretrained(last_dir).to(device)

# Skip weight decay for biases and one-dimensional normalization parameters.
groups = [{"params": [p for p in model.parameters() if p.requires_grad and (p.ndim > 1) == decay],
           "weight_decay": 0.01 if decay else 0.0} for decay in (True, False)]
optimizer = torch.optim.AdamW(groups, lr=LR)
scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP, STEPS)
scaler = torch.amp.GradScaler("cuda")
if history and not finished:
    state = torch.load(last_dir / "training.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    del state
    print("Restored the optimizer, scheduler and gradient scaler.")
print("Next epoch", "already finished" if finished else len(history) + 1)

# %% 16 | Run one training epoch with mixed precision
def train_epoch(epoch):
    # Seed by epoch so a resumed run uses the same shuffle and dropout seeds.
    torch.manual_seed(SEED + epoch)
    model.train()
    total = torch.zeros((), device=device)
    skipped = 0
    seen = 0
    for data in tqdm(train_loader, desc=f"Train {epoch}/{EPOCHS}"):
        data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**data).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss. The prior epoch is still on Drive.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # FP16 overflow skips the optimizer step. Advance the schedule only after an update.
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        else:
            skipped += 1
        n = data["labels"].size(0)
        seen += n
        total += loss.detach().float() * n
    assert seen == len(train_df) and skipped < len(train_loader)
    optimizer.zero_grad(set_to_none=True)
    return total.item() / seen, skipped

# %% 17 | Measure performance on validation only
classes = [0, 1, 2]
names = [id2label[i] for i in classes]
def metrics(y, pred):
    values = f1_score(y, pred, labels=classes, average=None, zero_division=0)
    return dict(n=len(y), accuracy=float(accuracy_score(y, pred)), macro_f1=float(values.mean()),
                **{f"f1_{name}": float(v) for name, v in zip(names, values)})

@torch.inference_mode()
def validate(net):
    net.eval()
    scores, actual, total_loss = [], [], 0.0
    for data in tqdm(val_loader, desc="Validate", leave=False):
        actual.extend(data["labels"].tolist())
        data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        out = net(**data)
        total_loss += out.loss.item() * len(data["labels"])
        scores.append(out.logits.float().softmax(dim=-1).cpu())
    probs = torch.cat(scores).numpy()
    assert np.isfinite(probs).all() and np.isfinite(total_loss)
    truth = np.asarray(actual)
    np.testing.assert_array_equal(truth, val_df.label.to_numpy())
    return total_loss / len(truth), truth, probs

def summarize(truth, pred):
    result = metrics(truth, pred)
    for group, field, value in [("egypt", "dialect", "egypt"), ("sarcastic", "sarcasm", "sarcastic")]:
        mask = val_df[field].eq(value).fillna(False).to_numpy(dtype=bool)
        if mask.any():
            result[group + "_macro_f1"] = metrics(truth[mask], pred[mask])["macro_f1"]
    return result

# %% 18 | Train and checkpoint each completed epoch
for epoch in range(len(history) + 1, EPOCHS + 1):
    if finished:
        break
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    train_loss, skipped = train_epoch(epoch)
    valid_loss, truth, probs = validate(model)
    pred = probs.argmax(axis=1)
    report = summarize(truth, pred)
    counts = np.bincount(pred, minlength=3).tolist()
    if 0 in counts:
        print("Warning: at least one class received no predictions.", dict(zip(names, counts)))
    best_so_far = max([r["macro_f1"] for r in history], default=-1.0)
    improved = report["macro_f1"] > best_so_far
    stale = 0 if improved else history[-1]["stale"] + 1
    finished = epoch == EPOCHS or stale >= PATIENCE
    record = dict(epoch=epoch, train_loss=train_loss, val_loss=valid_loss, **report,
                  skipped_steps=skipped, stale=stale, finished=finished, predictions=counts,
                  peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                  seconds_before_save=round(time.monotonic() - start, 1))
    print(f"Epoch {epoch} | train loss {train_loss:.4f} | validation loss {valid_loss:.4f} | "
          f"macro-F1 {report['macro_f1']:.2%} | Egypt {report['egypt_macro_f1']:.2%}")
    print("Predicted counts", dict(zip(names, counts)), "| skipped updates", skipped)
    dest = RUN / f"epoch_{epoch}"
    dest.mkdir(exist_ok=True)
    model.save_pretrained(dest, safe_serialization=True)
    tokenizer.save_pretrained(dest)
    if not finished:
        torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict()), dest / "training.pt")
    save_json(dest / "complete.json", record)
    history.append(record)
    pd.DataFrame(history).to_csv(RUN / "history.csv", index=False)
    print("Completed checkpoint", dest)
    if finished and epoch < EPOCHS:
        print("Stopped after one epoch without a new best validation macro-F1.")
best = max(history, key=lambda r: r["macro_f1"])
BEST_DIR = RUN / f"epoch_{best['epoch']}"
print("Best checkpoint", BEST_DIR)
print(pd.DataFrame(history)[["epoch", "train_loss", "val_loss", "accuracy", "macro_f1",
                              "egypt_macro_f1", "skipped_steps"]].round(5).to_string(index=False))

# %% 19 | Reload the winning model and compare it with Session 1
model = AutoModelForSequenceClassification.from_pretrained(BEST_DIR).to(device)
_, truth, probs = validate(model)
pred = probs.argmax(axis=1)
summary = summarize(truth, pred)
print(classification_report(truth, pred, labels=classes, target_names=names, digits=4, zero_division=0))
cm = pd.DataFrame(confusion_matrix(truth, pred, labels=classes), index=names, columns=names)
print("Confusion matrix. Rows are actual labels and columns are predictions.")
print(cm)
cm.to_csv(RUN / "confusion_matrix.csv")
groups_eval = {"overall": np.ones(len(truth), dtype=bool),
               "egypt": val_df.dialect.eq("egypt").fillna(False).to_numpy(dtype=bool),
               "sarcastic": val_df.sarcasm.eq("sarcastic").fillna(False).to_numpy(dtype=bool)}
baseline = {"overall": .6727, "egypt": .6592, "sarcastic": .4355}
rows = []
for name, mask in groups_eval.items():
    if not mask.any():
        continue
    row = metrics(truth[mask], pred[mask])
    rows.append(dict(group=name, **row, balanced_lr_macro_f1=baseline[name],
                     delta_pp=100*(row["macro_f1"] - baseline[name])))
comparison = pd.DataFrame(rows)
comparison.to_csv(RUN / "validation_comparison.csv", index=False)
print("Validation results. Delta is in percentage points vs rounded balanced LR scores.")
print(comparison.round(4).to_string(index=False))
save_json(RUN / "best.json", dict(folder=BEST_DIR.name, epoch=best["epoch"], **summary))

# %% 20 | Export validation predictions and select errors for human review
review = val_df[["tweet", TEXT_COLUMN, "sentiment", "dialect", "sarcasm", "source"]].copy()
review.insert(0, "validation_row", np.arange(len(review)))
review["prediction"] = [id2label[int(i)] for i in pred]
review["max_softmax"] = probs.max(axis=1)
for i, name in enumerate(names):
    review["p_" + name] = probs[:, i]
review["correct"] = truth == pred
review.to_csv(RUN / "validation_predictions.csv", index=False, encoding="utf-8-sig")
wrong = review.loc[~review.correct]
sample = wrong.sample(n=min(20, len(wrong)), random_state=SEED).copy()
sample["error_type"] = ""
sample["review_note"] = ""
review_path = RUN / "review_20.csv"
if not review_path.exists():
    sample.to_csv(review_path, index=False, encoding="utf-8-sig")
print(f"Validation errors {len(wrong)} / {len(review)}. Review up to 20 examples manually.")
print("Results folder", RUN)
print("Use this model for inference", BEST_DIR)
print("No test data was loaded.")
