"""Session 2, Cells 27–30. Run with %run -i /content/camelbert_batch3.py in Colab.
Then run review_errors(), label_ner() and score_ner(). No training or test data.
"""
# %% 27 | Recover the saved validation rows and check alignment.
import json
import re
from pathlib import Path
import pandas as pd

cx_dir = Path(globals().get("RUN", "/content/drive/MyDrive/Arabic_CX/session_2/6f08118018d0"))
if not cx_dir.exists():
    from google.colab import drive
    drive.mount("/content/drive")
cx_rows = pd.read_csv(cx_dir / "combined_validation_predictions.csv", keep_default_na=False)
cx_sample = pd.read_csv(cx_dir / "review_20.csv", keep_default_na=False)
assert len(cx_rows) == 1195 and cx_rows.validation_row.is_unique
assert len(cx_sample) == 20 and cx_sample.validation_row.is_unique
cx_ok = cx_rows.prediction.eq(cx_rows.sentiment)
cx_ref = cx_rows.reference_prediction.eq(cx_rows.sentiment)
assert (cx_ok.sum(), cx_ref.sum(), (~cx_ok & ~cx_ref).sum()) == (918, 824, 178)
cx_check = cx_rows.set_index("validation_row").loc[cx_sample.validation_row]
for cx_col in ["tweet", "sentiment", "prediction"]:
    assert cx_check[cx_col].tolist() == cx_sample[cx_col].tolist(), cx_col
assert (cx_sample.prediction != cx_sample.sentiment).all()
cx_sample["reference_prediction"] = cx_check.reference_prediction.to_numpy()
cx_sample["model_input"] = cx_check.text_transformer.to_numpy()
cx_counts = pd.DataFrame({
    "support": cx_rows.sentiment.value_counts(),
    "reference_correct": cx_rows[cx_ref].sentiment.value_counts(),
    "fine_correct": cx_rows[cx_ok].sentiment.value_counts()
}).fillna(0).astype(int)
cx_counts["delta_correct"] = cx_counts.fine_correct - cx_counts.reference_correct
print(cx_counts.to_string())
cx_counts.to_csv(cx_dir / "correct_by_class.csv")
print("Net additional correct messages:", cx_counts.delta_correct.sum())
print("Validation row counts by source")
print(pd.crosstab(cx_rows.source, cx_rows.dialect))
cx_work = cx_dir / "review_batch3"
cx_work.mkdir(exist_ok=True)
def cx_save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
def cx_read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

# %% 28 | Examine untruncated text and record a human assessment for each error.
cx_reasons = ["sarcasm", "negation", "code-switching", "Arabizi", "reported speech",
              "ambiguous label", "missing context", "dialect/slang", "preprocessing",
              "other", "uncertain"]
def review_errors():
    """One primary explanation plus a short evidence note. Type q to pause."""
    path = cx_work / "error_notes.json"
    notes = cx_read(path)
    print("Keep the original label. Record a plausible explanation, not a proven cause.")
    print(" | ".join(f"{i+1} {r}" for i,r in enumerate(cx_reasons)))
    for idx,r in cx_sample.iterrows():
        key = str(r.validation_row)
        if key in notes:
            continue
        print(f"\n{idx+1}/20 | validation row {key}\n{r.tweet}\nModel input: {r.model_input}")
        print(f"Gold {r.sentiment} | tuned {r.prediction} | reference {r.reference_prediction}"
              f" | {r.dialect} | {r.sarcasm} | max softmax {r.max_softmax:.3f}")
        while True:
            answer = input("Reason number + space + evidence, or q to pause: ").strip()
            if answer.lower() == "q":
                print("Saved",len(notes),"of 20. Call review_errors() to resume.")
                return
            parts = answer.split(maxsplit=1)
            if len(parts)==2 and parts[0] in [str(i+1) for i in range(len(cx_reasons))]:
                notes[key] = [cx_reasons[int(parts[0])-1],parts[1]]
                cx_save(path, notes)
                break
            print("Enter a number from 1 to 11 followed by a note.")
    frame = cx_sample.copy()
    frame["error_type"] = [notes[str(i)][0] for i in frame.validation_row]
    frame["review_note"] = [notes[str(i)][1] for i in frame.validation_row]
    frame.to_csv(cx_work/"errors_reviewed.csv",index=False,encoding="utf-8-sig")
    print(frame.error_type.value_counts())
    print("Reviewed 20 validation errors. Keep raw tweets private.")
    return frame[["validation_row","error_type","review_note"]]

# %% 29 | Synthetic diagnostic set. Numbers are fabricated examples. Never contact them.
cx_texts = """أنا اسمي مريم حسن والخط واقف من امبارح
محتاج أعرف أقرب فرع في مدينة نصر
عايز أكلم خدمة عملاء فودافون
طلبي رقم 483921 اتأخر
ممكن تتصلوا بيا على 01000000000 بعد الضهر؟
النت بيفصل كل شوية
محمد علي بلغ عن العطل في المعادي
فين فرع أورنج في الإسكندرية؟
محدش رد على طلب رقم ٨٧١٢٣
الخط مسجل باسم سارة محمود
أنا من طنطا وعندي مشكلة في التغطية
دفعت 250 جنيه ولسه الرصيد صفر
تواصلوا معايا على ٠١١١١١١١١١١ لو سمحتم
رقم الأوردر 71002 ومحتاج أغير الميعاد
الباقة بتخلص بسرعة جدا
عايز أنقل الخط من اتصالات لفودافون
يا ريت أحمد سمير يكلمني تاني
التغطية في القاهرة الجديدة ضعيفة
ممكن تراجعوا order #AB12009 من فضلكم
رقمي 01222222222 والخدمة مش شغالة
المندوب كريم لسه موصلش
أنا مسافر أسوان بكرة وهحتاج إنترنت
الراوتر عندي من شركة وي
هل ينفع أجدد قبل يوم 15؟
الطلب رقم 10004 هيوصل إمتى؟
هدى علي كلمتني من خدمة عملاء أورنج
من فضلكم كلموني على +201555555555
أنا في شبرا ومفيش شبكة خالص
الفاتورة اتخصمت مرتين النهارده
حالة الطلب رقم 7654321 لسه معلقة
فرع المنصورة فاتح يوم الجمعة؟
وصلتني رسالة من فودافون عن عرض جديد
سجلوا الشكوى باسم خالد حسين
رقم الطلب ٤٠٠٠١ ومحدش اتصل
النت بطيء من الساعة 9 بالليل
محتاج أغير رقم التواصل إلى 01010101010
أنا ساكن في الجيزة والشغل في الدقي
ممكن أكلم نور من الدعم الفني؟
كلمت شركة المصرية للاتصالات مرتين
عايز ألغي الأوردر رقم EG90012
هل في باقة أكبر من 100 جيجا؟
الحساب باسم دينا عادل في فرع حلوان
ابعتوا التحديث على ٠١٢٢٢٢٢٢٢٢٢
طلب رقم 55441 مسجل باسم يوسف
الشبكة في شرم الشيخ ممتازة
فاتورتي 420 جنيه وعايز أعرف السبب
اتصلوا على 01515151515 بخصوص الطلب رقم 66112
محمود من أورنج قال إن العطل اتحل
الفني جاي من بنها ولا من الزقازيق؟
شكرا جدا على سرعة الرد""".splitlines()
assert len(cx_texts) == len(set(cx_texts)) == 50
cx_types = ["PERS","LOC","ORG","MISC","PHONE","ORDER"]
cx_gold = cx_work / "ner_human_labels.json"
cx_pred_path = cx_work / "ner_predictions.json"
def cx_parse(text, answer):
    if answer.strip() == "-":
        return []
    spans = []
    for part in answer.split("|"):
        label,sep,value = part.partition("=")
        label,value = label.strip().upper(),value.strip()
        if not sep or label not in cx_types or not value or text.count(value)!=1:
            raise ValueError("Use TYPE=exact text once per span. Check spelling and spacing.")
        start = text.index(value)
        stop = start+len(value)
        if any(start<b and stop>a for _,a,b in spans):
            raise ValueError("Overlapping or duplicate spans. Please re-enter all spans.")
        spans.append([label,start,stop])
    return spans

def label_ner():
    """Human labels are keyed by exact message. Predictions stay hidden until scoring."""
    gold = cx_read(cx_gold)
    print("PERS people | LOC places | ORG companies | MISC other named entities")
    print("PHONE mobile number including any +country code | ORDER identifier only")
    print("Mark full names, exclude titles, generic words and attached prepositions.")
    print("Example: PERS=ليلى|LOC=سوهاج|ORDER=AB2211   No entity: -   Pause: q")
    for i,text in enumerate(cx_texts,1):
        if text in gold:
            continue
        print(f"\n{i}/50  {text}")
        while True:
            ans = input("Entities: ").strip()
            if ans.lower()=="q":
                print("Saved", len(gold),"labels. Call label_ner() to resume.")
                return
            try:
                gold[text]=cx_parse(text,ans)
            except ValueError as err:
                print(err)
                continue
            cx_save(cx_gold, gold)
            break
    print("50 labels saved. Now call score_ner().")

def correct_ner(row, answer):
    """Revise one annotation by 1-based message number before scoring."""
    assert 1 <= row <= 50
    gold = cx_read(cx_gold)
    text = cx_texts[row-1]
    gold[text] = cx_parse(text, answer)
    cx_save(cx_gold,gold)

# %% 30 | CAMeLBERT token classification plus two deterministic patterns.
cx_phone = re.compile(r"(?<![\d+])(?:\+?20|0)1[0125]\d{8}(?!\d)")
cx_order = re.compile(r"(?:الطلب|طلب(?:ي)?|الأوردر|الاوردر|order)\s*(?:رقم\s*)?[:#-]?\s*([a-z]{0,4}\d{4,12})(?!\w)",re.I)
def cx_rules(text):
    # Map one character to one character so offsets still refer to the original text.
    digits = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
    return ([["PHONE",*m.span()] for m in cx_phone.finditer(digits)] +
            [["ORDER",*m.span(1)] for m in cx_order.finditer(text)])
def cx_merge(text, entities):
    # Regex identifiers take precedence if a model prediction overlaps them.
    spans = cx_rules(text)
    for e in entities:
        tag = e["entity_group"].upper()
        if tag == "PER":
            tag = "PERS"
        a,b=int(e["start"]),int(e["end"])
        if tag not in cx_types[:4] or not (0<=a<b<=len(text)):
            raise ValueError(f"Check label and character offsets: {e}")
        if not any(a<y and b>x for _,x,y in spans):
            spans.append([tag,a,b])
    return spans

def run_ner():
    """Cache raw span predictions on Drive. A CPU suffices for this small set."""
    cache = cx_read(cx_pred_path)
    if set(cache)==set(cx_texts):
        print("All 50 NER predictions are already cached.")
        return
    from transformers import pipeline
    import torch
    ner = pipeline("token-classification", model="CAMeL-Lab/bert-base-arabic-camelbert-da-ner",
                   aggregation_strategy="simple", device=0 if torch.cuda.is_available() else -1)
    if getattr(ner.tokenizer, "is_fast", True) is False:
        raise ValueError("Use a fast tokenizer to preserve character offsets.")
    raw = ner(cx_texts, batch_size=8)
    assert len(raw)==50
    cache = {t:cx_merge(t,out) for t,out in zip(cx_texts,raw)}
    cx_save(cx_pred_path,cache)
    print("50 predictions cached privately. You can release the GPU after this message.")

def score_ner():
    gold, predicted = cx_read(cx_gold), cx_read(cx_pred_path)
    if set(gold)!=set(cx_texts):
        print("Finish label_ner() first. Saved",len(gold),"of 50.")
        return
    if set(predicted)!=set(cx_texts):
        print("Run run_ner() first.")
        return
    def items(source):
        return {(i,tag,a,b) for i,t in enumerate(cx_texts) for tag,a,b in source[t]}
    g,p = items(gold),items(predicted)
    rows = []
    for name,tags in [("overall",cx_types),("model_types",cx_types[:4]),("rule_types",cx_types[4:])]+[(x,[x]) for x in cx_types]:
        true = {x for x in g if x[1] in tags}
        guess = {x for x in p if x[1] in tags}
        tp,fp,fn = len(true&guess),len(guess-true),len(true-guess)
        def div(x,y): return x/y if y else float("nan")
        rows.append(dict(group=name, support=len(true), TP=tp, FP=fp, FN=fn,
                         precision=div(tp,tp+fp), recall=div(tp,tp+fn), f1=div(2*tp,2*tp+fp+fn)))
    table=pd.DataFrame(rows)
    table.to_csv(cx_work/"ner_scores.csv", index=False)
    mistakes=[(i+1,"FP" if x in p else "FN",tag,a,b,cx_texts[i][a:b],cx_texts[i])
              for x in sorted(p^g) for i,tag,a,b in [x]]
    pd.DataFrame(mistakes,columns=["row","error","type","start","end","span","text"]).to_csv(
        cx_work/"ner_errors.csv",index=False,encoding="utf-8-sig")
    print("Synthetic diagnostic only. Exact span and type. Undefined ratios appear as NaN.")
    print(table.round(4).to_string(index=False))
    print(cx_work)

print("Review folder",cx_work)
run_ner()
print("Next: review_errors(), then label_ner(), then score_ner(). Each can run in a separate cell.")
