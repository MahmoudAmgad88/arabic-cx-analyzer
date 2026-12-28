from fastapi.testclient import TestClient

from api.main import create_app
from src.cx.ner import extract_entities


class FakeAnalyzer:
    def analyze(self, text):
        return {"entities": extract_entities(text, [])}


def test_mobile_numbers():
    for number in ["01000000000", "+201555555555", "٠١٢٢٢٢٢٢٢٢٢"]:
        match, = extract_entities("رقمي " + number, [])
        assert match["text"] == number and match["type"] == "PHONE"


def test_order_and_price():
    assert not extract_entities("الفاتورة 4500 جنيه", [])
    for text, expected in [("طلب رقم ٤٨٣٩٢١", "٤٨٣٩٢١"), ("order #EG12345", "EG12345")]:
        match, = extract_entities(text, [])
        assert match["type"] == "ORDER" and match["text"] == expected


def test_identifiers_override_model():
    text = "مريم طلب رقم 483921"
    predictions = [dict(entity_group="PER", start=0, end=4),
                   dict(entity_group="MISC", start=len(text)-6, end=len(text))]
    entities = extract_entities(text, predictions)
    assert [(e["type"], e["text"]) for e in entities] == [("PERS", "مريم"), ("ORDER", "483921")]


def test_request_validation():
    with TestClient(create_app(FakeAnalyzer)) as client:
        for body in [{}, {"text": " "}, {"text": "س"*501}]:
            assert client.post("/analyze", json=body).status_code == 422


def test_health_and_inference():
    with TestClient(create_app(FakeAnalyzer)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        text = "  رقم الطلب 12345"
        response = client.post("/analyze", json={"text": text})
        assert response.status_code == 200
        item, = response.json()["entities"]
        assert text[item["start"]:item["end"]] == "12345"
