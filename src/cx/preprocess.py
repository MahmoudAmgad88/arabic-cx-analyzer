import re
import unicodedata

URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s]+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
TASHKEEL_PATTERN = re.compile(r"[\u064B-\u065F\u0670]")
REPEATED_PATTERN = re.compile(r"([ء-غف-ي])\1{2,}")
WHITESPACE_PATTERN = re.compile(r"\s+")


# Creates a character translation table.
ARABIC_MAPPING = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
})


def light_preprocess(text: str) -> str:
    """Apply minimal cleaning for transformer experiments."""

    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = unicodedata.normalize("NFC", text)
    text = URL_PATTERN.sub(" URL ", text)
    text = MENTION_PATTERN.sub(" USER ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    return text


def preprocess_arabic(
    text: str,
    normalize_ta_marbuta: bool = False,
) -> str:
    """Normalize Arabic text for the TF-IDF baseline."""

    text = light_preprocess(text)
    text = TASHKEEL_PATTERN.sub("", text)
    text = text.replace("ـ", "")
    text = text.translate(ARABIC_MAPPING)

    if normalize_ta_marbuta:
        text = text.replace("ة", "ه")

    text = REPEATED_PATTERN.sub(r"\1\1", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    return text