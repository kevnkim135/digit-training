import base64
import io

import pytest
from PIL import Image, ImageDraw

from .shapes import SHAPES

STROKES = SHAPES[r"\forall"]


def png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_healthz_reports_model_version(client, classifier):
    assert client.get("/healthz").json() == {"status": "ok", "model_version": classifier.version}


def test_index_page_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "<canvas" in res.text
    assert res.headers["x-content-type-options"] == "nosniff"


def test_symbols_endpoint(client, classifier):
    symbols = client.get("/api/v1/symbols").json()
    assert len(symbols) == len(classifier.classes)
    assert symbols[0] == {"index": 0, "latex": r"\in", "name": "element of", "unicode": "∈"}


def test_predict_strokes(client):
    res = client.post("/api/v1/predict", json={"strokes": STROKES, "top_k": 5})
    assert res.status_code == 200, res.text
    body = res.json()
    cands = body["candidates"]
    assert len(cands) == 5
    probs = [c["probability"] for c in cands]
    assert probs == sorted(probs, reverse=True)
    assert 0 < sum(probs) <= 1.0001
    assert body["latex"] == cands[0]["latex"]
    assert body["docs_latex"] == f"$$ {body['latex']} $$"
    assert body["input_preview"].startswith("data:image/png;base64,")


def test_strokes_are_scale_invariant(client):
    a = client.post("/api/v1/predict", json={"strokes": STROKES}).json()
    scaled = [[(x * 2.5 + 40, y * 2.5) for x, y in s] for s in STROKES]
    b = client.post("/api/v1/predict", json={"strokes": scaled}).json()
    assert a["candidates"] == b["candidates"]


@pytest.mark.parametrize("bg,ink", [("white", "black"), ("black", "white")])
def test_predict_image_upload(client, bg, ink):
    img = Image.new("RGB", (300, 300), bg)
    ImageDraw.Draw(img).line([(40, 30), (150, 270), (260, 30)], fill=ink, width=10)
    res = client.post("/api/v1/predict", json={"image": png_data_url(img), "top_k": 3})
    assert res.status_code == 200, res.text
    assert len(res.json()["candidates"]) == 3


def test_image_accepts_raw_base64_without_data_url_prefix(client):
    img = Image.new("L", (100, 100), 255)
    ImageDraw.Draw(img).ellipse((10, 10, 90, 90), outline=0, width=5)
    raw = png_data_url(img).split(",", 1)[1]
    assert client.post("/api/v1/predict", json={"image": raw}).status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"strokes": STROKES, "image": "aGVsbG8="},
        {"strokes": []},
        {"strokes": [[[5, 5]]]},
        {"strokes": STROKES, "top_k": 0},
        {"strokes": STROKES, "top_k": 11},
        {"strokes": [[[1, 2, 3]]]},
        {"image": "not base64!!"},
        {"image": base64.b64encode(b"definitely not an image").decode()},
        {"image": png_data_url(Image.new("L", (50, 50), 255))},  # blank
    ],
)
def test_predict_rejects_bad_input(client, payload):
    res = client.post("/api/v1/predict", json=payload)
    assert res.status_code == 422, res.text


def test_predict_rejects_non_finite_coordinates(client):
    body = '{"strokes": [[[0, 0], [NaN, 5]]]}'  # Python's json accepts NaN; we must not
    res = client.post("/api/v1/predict", content=body, headers={"content-type": "application/json"})
    assert res.status_code == 422
    assert "input" not in res.json()["detail"][0]


def test_validation_errors_do_not_echo_large_inputs(client):
    huge = "A" * 3_000_001  # over the size limit
    res = client.post("/api/v1/predict", json={"image": huge})
    assert res.status_code == 422
    assert len(res.content) < 1000
