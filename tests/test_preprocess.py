import pytest

from src.cx.preprocess import (
    preprocess_arabic,
    light_preprocess,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("أحمد", "احمد"),
        ("الإنترنت", "الانترنت"),
        ("على", "علي"),
        ("الخِدْمَة", "الخدمة"),
        ("الخدمـــة", "الخدمة"),
        ("حلووووو", "حلوو"),
        ("الله", "الله"),
        ("مش شغال", "مش شغال"),
        ("مفيش مشكلة", "مفيش مشكلة"),
        ("الخدمة 😡", "الخدمة 😡"),
        ("Order رقم 12345", "Order رقم 12345"),
        ("  النت   بطيء  ", "النت بطيء"),
        ("شكرا @Vodafone", "شكرا USER"),
        ("شوف https://example.com", "شوف URL"),
        ("", ""),
    ],
)
def test_arabic_preprocessing(raw, expected):
    assert preprocess_arabic(raw) == expected

#Compares the actual result against the expected result.
#- Match → Test passes.
#- Mismatch → Test fails with diagnostic information.

def test_ta_marbuta_normalization():
    assert preprocess_arabic("خدمة", True) == "خدمه"


def test_transformer_preserves_spelling():
    text = "الإنترنت وحش أويييي 😡"
    assert light_preprocess(text) == text

# Exception testing
# We verify that the function handles invalid input according to its defined contract.

@pytest.mark.parametrize("invalid", [None, 123, [], {}])
def test_invalid_input(invalid):
    with pytest.raises(TypeError):
        preprocess_arabic(invalid)

#Idempotency
# means applying the same transformation multiple times produces the same result as applying it once.
def test_idempotency():
    text = "الخِدْمـــة ممتاااازة جداً 😍"
    cleaned = preprocess_arabic(text)

    assert preprocess_arabic(cleaned) == cleaned