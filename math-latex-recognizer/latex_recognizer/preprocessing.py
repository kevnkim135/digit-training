"""Image preprocessing shared by training, the Python API and the Chrome extension.

Every image the model sees -- HASYv2 training samples, canvas drawings and
uploaded images -- goes through ``fit_to_frame``. The Chrome extension runs
an exact JavaScript port (``extension/lib/preprocess.js``), so every step is
defined with integer or plain IEEE-754 arithmetic rather than library resize /
line-drawing routines, which would differ between Python and the browser.
``tests/test_js_parity.py`` checks both implementations produce identical bits.

Model input convention (matches HASYv2 after inversion):
  * 32x32, float32, values exactly 0.0 or 1.0
  * ink = 1.0, background = 0.0
  * the ink's bounding box is scaled (aspect ratio preserved) so its longer
    side spans all 32 pixels, and it is centred along the shorter side.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image

IMG_SIZE = 32
STROKE_WIDTH = 2  # HASYv2 strokes are ~2 px wide at 32x32 (measured run-length mode)
RENDER_SCALE = 8  # strokes are rasterised at 8x resolution, then fitted to 32x32
MAX_DIMENSION = 4096  # reject absurdly large uploads before decoding pixels

Point = Sequence[float]
Stroke = Sequence[Point]


class EmptyInputError(ValueError):
    """Raised when an input contains no ink to classify."""


def _overlaps(n: int, d: int) -> np.ndarray:
    """(d, n) matrix of overlap lengths between d output pixels and n source
    pixels along one axis, in units where output pixel i spans [i*n, (i+1)*n)
    and source pixel k spans [k*d, (k+1)*d). All values are integers."""
    i = np.arange(d, dtype=np.int64)[:, None]
    k = np.arange(n, dtype=np.int64)[None, :]
    lo = np.maximum(i * n, k * d)
    hi = np.minimum((i + 1) * n, (k + 1) * d)
    return np.clip(hi - lo, 0, None).astype(np.float64)


def fit_to_frame(ink: np.ndarray, any_ink_when_shrinking: bool = True) -> np.ndarray:
    """Crops ``ink`` (HxW; ink where value >= 0.5) to its bounding box and fits
    it into the 32x32 binary model frame.

    Each output pixel's ink coverage is computed exactly (integer overlap
    areas). An output pixel is ink if coverage >= 50%, except when shrinking
    with ``any_ink_when_shrinking``: then any ink at all counts, which keeps
    thin strokes from large images/screenshots intact. Rendered strokes, whose
    width is already chosen for the 32 px target, pass False.
    """
    if ink.ndim != 2:
        raise ValueError(f"expected a 2-D ink map, got shape {ink.shape}")
    mask = ink >= 0.5
    if not mask.any():
        raise EmptyInputError("no ink found in the input")

    ys, xs = np.nonzero(mask)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    m = max(h, w)
    # round-half-up(dim * 32 / m), in exact integer arithmetic
    new_h = min(IMG_SIZE, max(1, (2 * h * IMG_SIZE + m) // (2 * m)))
    new_w = min(IMG_SIZE, max(1, (2 * w * IMG_SIZE + m) // (2 * m)))

    if (new_h, new_w) == (h, w):
        fitted = crop
    else:
        # covered[i, j] = ink area inside output pixel (i, j); the pixel's total
        # area is h * w. float64 matmul of integer values below 2**53 is exact.
        covered = _overlaps(h, new_h) @ crop.astype(np.float64) @ _overlaps(w, new_w).T
        if m > IMG_SIZE and any_ink_when_shrinking:
            fitted = covered > 0
        else:
            fitted = 2 * covered >= h * w

    out = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    top = (IMG_SIZE - new_h) // 2
    left = (IMG_SIZE - new_w) // 2
    out[top : top + new_h, left : left + new_w] = fitted
    return out


def rgba_to_mask(rgba: np.ndarray) -> np.ndarray:
    """(H, W, 4) uint8 RGBA -> boolean ink mask.

    Transparent pixels count as white background. Dark-on-light is the
    expected convention (HASYv2, paper, the web canvas); light-on-dark images
    (e.g. a white-on-black MNIST-style drawing) are detected from the border
    and inverted. Integer arithmetic only, mirrored in preprocess.js.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"expected an (H, W, 4) RGBA array, got shape {rgba.shape}")
    px = rgba.astype(np.int64)
    a = px[..., 3]
    # composite over white: c' = round((c*a + 255*(255-a)) / 255)
    rgb = (px[..., :3] * a[..., None] + 255 * (255 - a[..., None]) + 127) // 255
    # ITU-R 601-2 luma, Pillow's fixed-point formula
    lum = (rgb[..., 0] * 19595 + rgb[..., 1] * 38470 + rgb[..., 2] * 7471 + 0x8000) >> 16

    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    # mean border ink (1 - lum/255) > 0.5  <=>  2 * sum(255 - lum) > 255 * n
    if 2 * int((255 - border).sum()) > 255 * border.size:
        return lum >= 128  # light-on-dark: light pixels are ink
    return lum <= 127  # ink = 1 - lum/255 >= 0.5


def image_to_mask(img: Image.Image) -> np.ndarray:
    if img.width > MAX_DIMENSION or img.height > MAX_DIMENSION:
        raise ValueError(f"image too large (max {MAX_DIMENSION}px per side)")
    return rgba_to_mask(np.asarray(img.convert("RGBA"), dtype=np.uint8))


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Full pipeline for raster input (HASYv2 PNGs and uploaded images)."""
    return fit_to_frame(image_to_mask(img))


def render_strokes(strokes: Sequence[Stroke]) -> np.ndarray:
    """Rasterises pen strokes (lists of (x, y) points, any coordinate scale)
    the way HASYv2 was produced from write-math.com recordings: the drawing is
    scaled so its longer side fills the frame and drawn with ~2 px lines.

    Lines are drawn as round-capped "capsules": a pixel is ink if its centre is
    within ``radius`` of any segment. This is plain IEEE-754 arithmetic in a
    fixed order, so preprocess.js reproduces it bit for bit.
    """
    points = [(float(p[0]), float(p[1])) for stroke in strokes for p in stroke]
    if not points:
        raise EmptyInputError("no strokes to render")
    arr = np.asarray(points, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("stroke coordinates must be finite numbers")

    min_x, min_y = float(arr[:, 0].min()), float(arr[:, 1].min())
    extent = max(float(arr[:, 0].max()) - min_x, float(arr[:, 1].max()) - min_y)
    if extent == 0.0:
        raise EmptyInputError("the drawing is a single point")
    # The rendered ink spans ~`size` px including the line width, so after
    # fitting to 32 px lines end up STROKE_WIDTH wide.
    size = IMG_SIZE * RENDER_SCALE
    radius = STROKE_WIDTH * RENDER_SCALE / 2
    margin = radius + 1
    scale = (size - 2 * margin) / extent
    r2 = radius * radius

    grid = np.zeros((size, size), dtype=bool)
    for stroke in strokes:
        pts = [((float(p[0]) - min_x) * scale + margin, (float(p[1]) - min_y) * scale + margin) for p in stroke]
        if not pts:
            continue
        segments = list(zip(pts[:-1], pts[1:], strict=True)) if len(pts) > 1 else [(pts[0], pts[0])]
        for (ax, ay), (bx, by) in segments:
            x0 = max(0, math.ceil(min(ax, bx) - radius - 0.5))
            x1 = min(size - 1, math.floor(max(ax, bx) + radius - 0.5))
            y0 = max(0, math.ceil(min(ay, by) - radius - 0.5))
            y1 = min(size - 1, math.floor(max(ay, by) + radius - 0.5))
            if x0 > x1 or y0 > y1:
                continue
            cx = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] + 0.5
            cy = np.arange(y0, y1 + 1, dtype=np.float64)[:, None] + 0.5
            dx, dy = bx - ax, by - ay
            seg2 = dx * dx + dy * dy
            if seg2 == 0.0:
                ex, ey = cx - ax, cy - ay
            else:
                t = np.clip(((cx - ax) * dx + (cy - ay) * dy) / seg2, 0.0, 1.0)
                ex, ey = cx - (ax + t * dx), cy - (ay + t * dy)
            grid[y0 : y1 + 1, x0 : x1 + 1] |= ex * ex + ey * ey <= r2

    return fit_to_frame(grid, any_ink_when_shrinking=False)


def to_bits(x: np.ndarray) -> bytes:
    """Packs a 32x32 binary model input into 128 bytes (for storage/caching)."""
    if x.shape != (IMG_SIZE, IMG_SIZE):
        raise ValueError(f"expected shape {(IMG_SIZE, IMG_SIZE)}, got {x.shape}")
    return np.packbits(x.astype(bool)).tobytes()


def from_bits(data: bytes) -> np.ndarray:
    """Inverse of ``to_bits``."""
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: IMG_SIZE * IMG_SIZE]
    return bits.reshape(IMG_SIZE, IMG_SIZE).astype(np.float32)
