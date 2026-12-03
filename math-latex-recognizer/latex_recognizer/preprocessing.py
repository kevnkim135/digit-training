"""Image preprocessing shared by training and serving.

Every image the model sees -- HASYv2 training samples, canvas drawings and
uploaded images -- goes through ``fit_to_frame``, so the training and inference
pipelines cannot drift apart.

Model input convention (matches HASYv2 after inversion):
  * 32x32, float32, values exactly 0.0 or 1.0
  * ink = 1.0, background = 0.0
  * the ink's bounding box is scaled (aspect ratio preserved) so its longer
    side spans all 32 pixels, and it is centred along the shorter side.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 32
STROKE_WIDTH = 2  # HASYv2 strokes are ~2 px wide at 32x32 (measured run-length mode)
INK_THRESHOLD = 0.5  # binarisation threshold for full-resolution ink
RENDER_SCALE = 8  # strokes are rasterised at 8x resolution, then fitted to 32x32
MAX_DIMENSION = 4096  # reject absurdly large uploads before decoding pixels

Point = Sequence[float]
Stroke = Sequence[Point]


class EmptyInputError(ValueError):
    """Raised when an input contains no ink to classify."""


def fit_to_frame(ink: np.ndarray, any_ink_when_shrinking: bool = True) -> np.ndarray:
    """Crops ``ink`` (HxW, ink-high, values in [0, 1]) to its bounding box and
    fits it into the 32x32 binary model frame.

    When the crop has to be shrunk, ``any_ink_when_shrinking`` makes an output
    pixel ink if *any* source pixel it covers is ink. That keeps thin strokes
    from large images/screenshots intact (a 2 px pen line in a 1600 px image
    would otherwise vanish). Rendered strokes, whose width is already chosen
    for the 32 px target, pass False and use a 50% coverage threshold.
    """
    if ink.ndim != 2:
        raise ValueError(f"expected a 2-D ink map, got shape {ink.shape}")
    mask = ink >= INK_THRESHOLD
    if not mask.any():
        raise EmptyInputError("no ink found in the input")

    ys, xs = np.nonzero(mask)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = IMG_SIZE / max(h, w)
    new_h = min(IMG_SIZE, max(1, round(h * scale)))
    new_w = min(IMG_SIZE, max(1, round(w * scale)))

    if (new_h, new_w) == (h, w):
        fitted = crop.astype(np.float32)
    else:
        # BOX filtering = area averaging, so a pixel's value is its ink coverage.
        # Float ("F") mode so a tiny non-zero coverage is not rounded away.
        img = Image.fromarray(crop.astype(np.float32))
        coverage = np.asarray(img.resize((new_w, new_h), Image.Resampling.BOX), dtype=np.float32)
        if scale < 1.0 and any_ink_when_shrinking:
            fitted = (coverage > 1e-6).astype(np.float32)
        else:
            fitted = (coverage >= INK_THRESHOLD).astype(np.float32)

    out = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    top = (IMG_SIZE - new_h) // 2
    left = (IMG_SIZE - new_w) // 2
    out[top : top + new_h, left : left + new_w] = fitted
    return out


def image_to_ink(img: Image.Image) -> np.ndarray:
    """Converts a PIL image to an ink-high float map in [0, 1].

    Transparent pixels are treated as background. Dark-on-light is the expected
    convention (HASYv2, paper, the web canvas); light-on-dark images (e.g. a
    white-on-black MNIST-style drawing) are detected from the border and
    inverted.
    """
    if img.width > MAX_DIMENSION or img.height > MAX_DIMENSION:
        raise ValueError(f"image too large (max {MAX_DIMENSION}px per side)")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba)
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    ink = 1.0 - gray

    border = np.concatenate([ink[0, :], ink[-1, :], ink[:, 0], ink[:, -1]])
    if border.mean() > 0.5:  # background is dark -> the drawing is light-on-dark
        ink = 1.0 - ink
    return ink


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Full pipeline for raster input (HASYv2 PNGs and uploaded images)."""
    return fit_to_frame(image_to_ink(img))


def render_strokes(strokes: Sequence[Stroke]) -> np.ndarray:
    """Rasterises pen strokes (lists of (x, y) points, any coordinate scale)
    the way HASYv2 was produced from write-math.com recordings: the drawing is
    scaled so its longer side fills the frame and drawn with ~2 px lines."""
    points = [(float(p[0]), float(p[1])) for stroke in strokes for p in stroke]
    if not points:
        raise EmptyInputError("no strokes to render")
    arr = np.asarray(points, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("stroke coordinates must be finite numbers")

    min_xy = arr.min(axis=0)
    extent = float((arr.max(axis=0) - min_xy).max())
    if extent == 0.0:
        raise EmptyInputError("the drawing is a single point")
    # The rendered ink spans ~`size` px including the line width, so after
    # fitting to 32 px (factor IMG_SIZE / size) lines end up STROKE_WIDTH wide.
    size = IMG_SIZE * RENDER_SCALE
    width = STROKE_WIDTH * RENDER_SCALE
    margin = width // 2 + 1  # keep the full line width inside the canvas
    scale = (size - 2 * margin) / extent

    canvas = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    radius = width / 2
    for stroke in strokes:
        pts = [((p[0] - min_xy[0]) * scale + margin, (p[1] - min_xy[1]) * scale + margin) for p in stroke]
        if not pts:
            continue
        if len(pts) > 1:
            draw.line(pts, fill=255, width=width, joint="curve")
        for x, y in (pts[0], pts[-1]):  # round caps, like a pen tip
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

    ink = np.asarray(canvas, dtype=np.float32) / 255.0
    return fit_to_frame(ink, any_ink_when_shrinking=False)


def to_bits(x: np.ndarray) -> bytes:
    """Packs a 32x32 binary model input into 128 bytes (for storage/caching)."""
    if x.shape != (IMG_SIZE, IMG_SIZE):
        raise ValueError(f"expected shape {(IMG_SIZE, IMG_SIZE)}, got {x.shape}")
    return np.packbits(x.astype(bool)).tobytes()


def from_bits(data: bytes) -> np.ndarray:
    """Inverse of ``to_bits``."""
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: IMG_SIZE * IMG_SIZE]
    return bits.reshape(IMG_SIZE, IMG_SIZE).astype(np.float32)
