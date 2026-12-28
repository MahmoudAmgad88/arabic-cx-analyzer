"""Extract spans from original text, preserving character offsets."""
import re

PHONE = re.compile(r"(?<![\d+])(?:\+?20|0)1[0125]\d{8}(?!\d)")
ORDER = re.compile(
    r"(?:الطلب|طلب(?:ي)?|الأوردر|الاوردر|order)\s*(?:رقم\s*)?[:#-]?\s*"
    r"([a-z]{0,4}\d{4,12})(?!\w)", re.IGNORECASE
)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def extract_entities(text, predictions):
    """Match the Session 2 rules. End offsets are exclusive."""
    spans = [("PHONE", *m.span()) for m in PHONE.finditer(text.translate(DIGITS))]
    spans.extend(("ORDER", *m.span(1)) for m in ORDER.finditer(text))
    for e in predictions:
        tag = e["entity_group"].upper()
        if tag == "PER":
            tag = "PERS"
        a, b = int(e["start"]), int(e["end"])
        if tag not in {"PERS", "ORG", "LOC", "MISC"} or not 0 <= a < b <= len(text):
            raise ValueError("Unexpected NER label or offset")
        if not any(a < end and start < b for _, start, end in spans):
            spans.append((tag, a, b))
    return [
        {"type": tag, "text": text[a:b], "start": a, "end": b}
        for tag, a, b in sorted(spans, key=lambda item: item[1])
    ]
