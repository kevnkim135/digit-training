"""The Chrome extension's JavaScript must build exactly the same model input as
the Python preprocessing used for training, and its CNN must match TFLite.

Runs extension/lib/*.js under Node (skipped if Node isn't installed).
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from latex_recognizer.preprocessing import EmptyInputError, fit_to_frame, render_strokes, rgba_to_mask

from .shapes import SHAPES

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "tests" / "js" / "parity.mjs"
WEB_MODEL = ROOT / "extension" / "model"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def run_js(payload: dict) -> dict:
    proc = subprocess.run(
        ["node", str(HARNESS)], input=json.dumps(payload), capture_output=True, text=True, check=True, timeout=300
    )
    return json.loads(proc.stdout)


def bits(x: np.ndarray) -> str:
    return "".join("1" if v else "0" for v in x.reshape(-1))


def python_result(fn):
    try:
        return bits(fn())
    except EmptyInputError:
        return {"error": "EmptyInputError"}
    except ValueError:
        return {"error": "Error"}


def random_strokes(rng: np.random.Generator) -> list:
    """Varied, awkward stroke sets: random scales/offsets, single points,
    duplicate points, empty strokes, tiny and huge extents."""
    scale = 10 ** rng.uniform(-3, 6)
    offset = rng.uniform(-1e4, 1e4, size=2)
    strokes = []
    for _ in range(rng.integers(1, 5)):
        n = int(rng.integers(0, 40))
        walk = np.cumsum(rng.normal(size=(n, 2)), axis=0) * scale + offset
        pts = walk.tolist()
        if pts and rng.random() < 0.3:
            pts.insert(int(rng.integers(0, len(pts))), list(pts[0]))  # duplicate point
        strokes.append(pts)
    return strokes


def random_rgba(rng: np.random.Generator) -> np.ndarray:
    h, w = (int(v) for v in rng.integers(1, 160, size=2))
    kind = rng.integers(0, 4)
    img = np.full((h, w, 4), 255, dtype=np.uint8)
    if kind == 0:  # dark scribbles on white
        img[..., :3][rng.random((h, w)) < 0.05] = rng.integers(0, 120)
    elif kind == 1:  # white-on-black (inverted)
        img[..., :3] = 0
        img[..., :3][rng.random((h, w)) < 0.05] = 255
    elif kind == 2:  # random colours and alpha everywhere
        img = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    else:  # transparent background with opaque dark ink
        img[..., 3] = 0
        ink = rng.random((h, w)) < 0.05
        img[ink] = [20, 20, 20, 255]
    return img


def test_preprocessing_is_bit_identical():
    rng = np.random.default_rng(1234)
    stroke_cases = list(SHAPES.values()) + [random_strokes(rng) for _ in range(150)]
    stroke_cases += [[], [[]], [[[5, 5]]], [[[0, 0], [0, 0]]], [[[0, 0], [1e-9, 0]]]]
    rgba_cases = [random_rgba(rng) for _ in range(150)]
    # large images exercise the "any ink when shrinking" path
    big = np.full((900, 1300, 4), 255, dtype=np.uint8)
    for k in range(60, 1240, 3):
        big[450 + int(300 * math.sin(k / 90)), k, :3] = 0
    rgba_cases.append(big)

    encoded = [{"h": a.shape[0], "w": a.shape[1], "data": base64.b64encode(a.tobytes()).decode()} for a in rgba_cases]
    js = run_js({"strokes": stroke_cases, "rgba": encoded, "model_inputs": []})

    for i, case in enumerate(stroke_cases):
        assert js["strokes"][i] == python_result(lambda c=case: render_strokes(c)), f"strokes case {i}"
    for i, img in enumerate(rgba_cases):
        assert js["rgba"][i] == python_result(lambda a=img: fit_to_frame(rgba_to_mask(a))), f"rgba case {i}"


def test_js_cnn_matches_tflite(classifier):
    if not (WEB_MODEL / "model.json").exists():
        pytest.skip("web model not exported; run python -m training.export_web_model")
    meta = json.loads((WEB_MODEL / "model.json").read_text(encoding="utf-8"))
    assert [c["latex"] for c in meta["classes"]] == [c.latex for c in classifier.classes]

    rng = np.random.default_rng(7)
    inputs = [render_strokes(s) for s in SHAPES.values()]
    inputs += [(rng.random((32, 32)) < p).astype(np.float32) for p in (0.05, 0.15, 0.3) for _ in range(10)]
    js = run_js(
        {
            "strokes": [],
            "rgba": [],
            "model_dir": str(WEB_MODEL),
            "model_inputs": [x.reshape(-1).astype(int).tolist() for x in inputs],
        }
    )
    for x, js_probs in zip(inputs, js["probs"], strict=True):
        tfl = classifier.predict(x)
        assert np.abs(np.asarray(js_probs) - tfl).max() < 1e-4
        assert int(np.argmax(js_probs)) == int(np.argmax(tfl))
