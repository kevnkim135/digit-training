import io
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from latex_recognizer.preprocessing import (
    IMG_SIZE,
    EmptyInputError,
    fit_to_frame,
    from_bits,
    preprocess_image,
    render_strokes,
    to_bits,
)

from .shapes import SHAPES


def bbox(x):
    ys, xs = np.nonzero(x)
    return ys.min(), ys.max(), xs.min(), xs.max()


def assert_model_input(x):
    assert x.shape == (IMG_SIZE, IMG_SIZE)
    assert x.dtype == np.float32
    assert set(np.unique(x)) <= {0.0, 1.0}
    y0, y1, x0, x1 = bbox(x)
    # longer side of the ink spans the whole frame, like HASYv2
    assert max(y1 - y0 + 1, x1 - x0 + 1) == IMG_SIZE


@pytest.mark.parametrize("name", list(SHAPES))
def test_render_strokes_produces_hasy_style_input(name):
    x = render_strokes(SHAPES[name])
    assert_model_input(x)
    # HASYv2 ink coverage is 8-27% (5th-95th percentile)
    assert 0.05 < x.mean() < 0.30


def test_render_strokes_is_scale_and_translation_invariant():
    strokes = SHAPES[r"\forall"]
    moved = [[(px * 3.7 + 1000, py * 3.7 - 50) for px, py in s] for s in strokes]
    np.testing.assert_array_equal(render_strokes(strokes), render_strokes(moved))


def test_render_strokes_stroke_width_matches_hasy():
    # a long vertical line next to a horizontal line: line thickness should be ~2px
    x = render_strokes([[(0, 0), (0, 100)], [(0, 100), (100, 100)]])
    widths = [int(row.sum()) for row in x[5:25]]  # rows crossing only the vertical stroke
    assert all(1 <= w <= 3 for w in widths), widths


@pytest.mark.parametrize(
    "strokes,error",
    [
        ([], EmptyInputError),
        ([[]], EmptyInputError),
        ([[(5, 5)]], EmptyInputError),
        ([[(5, 5), (5, 5)]], EmptyInputError),
        ([[(0, 0), (math.nan, 3)]], ValueError),
    ],
)
def test_render_strokes_rejects_degenerate_input(strokes, error):
    with pytest.raises(error):
        render_strokes(strokes)


def drawn_image(size=200, bg=255, ink=0, mode="L", width=8):
    img = Image.new(mode, (size, size), bg)
    d = ImageDraw.Draw(img)
    d.line([(40, 30), (100, 170), (160, 30)], fill=ink, width=width)
    return img


def test_preprocess_image_dark_on_light():
    assert_model_input(preprocess_image(drawn_image()))


def test_preprocess_image_inverts_light_on_dark():
    normal = preprocess_image(drawn_image())
    inverted = preprocess_image(drawn_image(bg=0, ink=255))
    np.testing.assert_array_equal(normal, inverted)


def test_preprocess_image_transparent_background():
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))  # transparent *black*
    ImageDraw.Draw(img).line([(40, 30), (100, 170), (160, 30)], fill=(0, 0, 0, 255), width=8)
    np.testing.assert_array_equal(preprocess_image(img), preprocess_image(drawn_image()))


def test_preprocess_image_keeps_thin_strokes_in_large_images():
    img = drawn_image(size=1500, width=4)  # 4px stroke shrunk ~45x
    x = preprocess_image(img)
    assert_model_input(x)


def test_preprocess_image_blank_raises():
    with pytest.raises(EmptyInputError):
        preprocess_image(Image.new("L", (64, 64), 255))


def test_preprocess_image_rejects_huge_dimensions():
    with pytest.raises(ValueError):
        preprocess_image(Image.new("L", (5000, 10), 255))


def test_hasy_format_image_is_unchanged():
    # A HASYv2-style sample: binary, black-on-white RGB PNG, longer side fills
    # the frame, centred with floor rounding. Preprocessing must be a no-op.
    x = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    x[:, 9:11] = 1  # vertical bar, 32 tall
    x[0:2, 9:23] = 1  # top bar -> ink is 32 tall x 14 wide, left = (32-14)//2 = 9
    rgb = Image.fromarray(((1 - x) * 255).astype(np.uint8)).convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    np.testing.assert_array_equal(preprocess_image(Image.open(buf)), x)


def test_fit_to_frame_upscales_small_drawings():
    ink = np.zeros((100, 100), dtype=np.float32)
    ink[40:50, 45:47] = 1.0
    out = fit_to_frame(ink)
    y0, y1, _, _ = bbox(out)
    assert (y0, y1) == (0, IMG_SIZE - 1)


def test_bits_roundtrip():
    x = render_strokes(SHAPES[r"\sum"])
    packed = to_bits(x)
    assert len(packed) == IMG_SIZE * IMG_SIZE // 8
    np.testing.assert_array_equal(from_bits(packed), x)
