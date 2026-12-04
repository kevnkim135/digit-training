// Exact JavaScript port of latex_recognizer/preprocessing.py.
//
// The model only works if the browser builds the same 32x32 input the model
// was trained on, so every step here mirrors the Python implementation using
// integer or plain IEEE-754 arithmetic in the same order. tests/test_js_parity.py
// runs both on the same inputs and requires bit-identical results.

export const IMG_SIZE = 32;
export const STROKE_WIDTH = 2;
export const RENDER_SCALE = 8;
export const MAX_DIMENSION = 4096;

export class EmptyInputError extends Error {
  constructor(message) {
    super(message);
    this.name = "EmptyInputError";
  }
}

// For each of d output pixels along an axis of n source pixels: the list of
// [sourceIndex, overlapLength] pairs, in units where output pixel i spans
// [i*n, (i+1)*n) and source pixel k spans [k*d, (k+1)*d). All integers.
function axisOverlaps(n, d) {
  const result = [];
  for (let i = 0; i < d; i++) {
    const lo = i * n;
    const hi = (i + 1) * n;
    const list = [];
    for (let k = Math.floor(lo / d); k <= Math.floor((hi - 1) / d); k++) {
      const ov = Math.min(hi, (k + 1) * d) - Math.max(lo, k * d);
      if (ov > 0) list.push(k, ov);
    }
    result.push(list);
  }
  return result;
}

/**
 * Crops a binary mask (Uint8Array, 1 = ink, row-major H x W) to its bounding
 * box and fits it into the 32x32 model frame. Returns a Float32Array(1024) of
 * 0/1 values. Mirrors preprocessing.fit_to_frame.
 */
export function fitToFrame(mask, H, W, anyInkWhenShrinking = true) {
  let y0 = H, y1 = -1, x0 = W, x1 = -1;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (mask[row + x]) {
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
      }
    }
  }
  if (y1 < 0) throw new EmptyInputError("no ink found in the input");

  const h = y1 - y0 + 1;
  const w = x1 - x0 + 1;
  const m = Math.max(h, w);
  // round-half-up(dim * 32 / m), exact for these small integers
  const newH = Math.min(IMG_SIZE, Math.max(1, Math.floor((2 * h * IMG_SIZE + m) / (2 * m))));
  const newW = Math.min(IMG_SIZE, Math.max(1, Math.floor((2 * w * IMG_SIZE + m) / (2 * m))));
  const top = Math.floor((IMG_SIZE - newH) / 2);
  const left = Math.floor((IMG_SIZE - newW) / 2);
  const out = new Float32Array(IMG_SIZE * IMG_SIZE);

  if (newH === h && newW === w) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mask[(y0 + y) * W + x0 + x]) out[(top + y) * IMG_SIZE + left + x] = 1;
      }
    }
    return out;
  }

  // covered = ink area inside each output pixel; a pixel's total area is h*w.
  const cols = axisOverlaps(w, newW);
  const rows = axisOverlaps(h, newH);
  const rowCovered = new Float64Array(h * newW); // horizontal pass
  for (let k = 0; k < h; k++) {
    const src = (y0 + k) * W + x0;
    for (let j = 0; j < newW; j++) {
      const list = cols[j];
      let s = 0;
      for (let t = 0; t < list.length; t += 2) {
        if (mask[src + list[t]]) s += list[t + 1];
      }
      rowCovered[k * newW + j] = s;
    }
  }
  const anyInk = m > IMG_SIZE && anyInkWhenShrinking;
  const area = h * w;
  for (let i = 0; i < newH; i++) {
    const list = rows[i];
    for (let j = 0; j < newW; j++) {
      let covered = 0;
      for (let t = 0; t < list.length; t += 2) covered += list[t + 1] * rowCovered[list[t] * newW + j];
      if (anyInk ? covered > 0 : 2 * covered >= area) out[(top + i) * IMG_SIZE + left + j] = 1;
    }
  }
  return out;
}

/**
 * RGBA pixels (Uint8ClampedArray / Uint8Array, length H*W*4) -> ink mask.
 * Transparent = white; light-on-dark images are detected from the border and
 * inverted. Mirrors preprocessing.rgba_to_mask.
 */
export function rgbaToMask(data, H, W) {
  const n = H * W;
  const lum = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const a = data[4 * i + 3];
    const bg = 255 * (255 - a);
    const r = Math.floor((data[4 * i] * a + bg + 127) / 255);
    const g = Math.floor((data[4 * i + 1] * a + bg + 127) / 255);
    const b = Math.floor((data[4 * i + 2] * a + bg + 127) / 255);
    lum[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }
  // Same border samples as Python: top row, bottom row, left col, right col.
  let inkSum = 0;
  for (let x = 0; x < W; x++) inkSum += 255 - lum[x] + (255 - lum[(H - 1) * W + x]);
  for (let y = 0; y < H; y++) inkSum += 255 - lum[y * W] + (255 - lum[y * W + W - 1]);
  const count = 2 * W + 2 * H;
  const lightOnDark = 2 * inkSum > 255 * count;

  const mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) mask[i] = lightOnDark ? (lum[i] >= 128 ? 1 : 0) : (lum[i] <= 127 ? 1 : 0);
  return mask;
}

/** Full raster pipeline (screenshots, uploads). Mirrors preprocess_image. */
export function preprocessRGBA(data, H, W) {
  if (H > MAX_DIMENSION || W > MAX_DIMENSION) {
    throw new Error(`image too large (max ${MAX_DIMENSION}px per side)`);
  }
  return fitToFrame(rgbaToMask(data, H, W), H, W, true);
}

/**
 * Pen strokes ([[x, y], ...] per stroke, any scale) -> Float32Array(1024).
 * Round-capped lines: a pixel is ink if its centre is within `radius` of a
 * segment. Mirrors preprocessing.render_strokes operation for operation.
 */
export function renderStrokes(strokes) {
  let count = 0;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const stroke of strokes) {
    for (const p of stroke) {
      const x = Number(p[0]);
      const y = Number(p[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error("stroke coordinates must be finite numbers");
      count++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (count === 0) throw new EmptyInputError("no strokes to render");
  const extent = Math.max(maxX - minX, maxY - minY);
  if (extent === 0) throw new EmptyInputError("the drawing is a single point");

  const size = IMG_SIZE * RENDER_SCALE;
  const radius = (STROKE_WIDTH * RENDER_SCALE) / 2;
  const margin = radius + 1;
  const scale = (size - 2 * margin) / extent;
  const r2 = radius * radius;
  const grid = new Uint8Array(size * size);

  for (const stroke of strokes) {
    if (stroke.length === 0) continue;
    const pts = stroke.map((p) => [(Number(p[0]) - minX) * scale + margin, (Number(p[1]) - minY) * scale + margin]);
    const segs = pts.length > 1 ? pts.slice(0, -1).map((a, i) => [a, pts[i + 1]]) : [[pts[0], pts[0]]];
    for (const [[ax, ay], [bx, by]] of segs) {
      const x0 = Math.max(0, Math.ceil(Math.min(ax, bx) - radius - 0.5));
      const x1 = Math.min(size - 1, Math.floor(Math.max(ax, bx) + radius - 0.5));
      const y0 = Math.max(0, Math.ceil(Math.min(ay, by) - radius - 0.5));
      const y1 = Math.min(size - 1, Math.floor(Math.max(ay, by) + radius - 0.5));
      if (x0 > x1 || y0 > y1) continue;
      const dx = bx - ax;
      const dy = by - ay;
      const seg2 = dx * dx + dy * dy;
      for (let py = y0; py <= y1; py++) {
        const cy = py + 0.5;
        for (let px = x0; px <= x1; px++) {
          const cx = px + 0.5;
          let ex, ey;
          if (seg2 === 0) {
            ex = cx - ax;
            ey = cy - ay;
          } else {
            let t = ((cx - ax) * dx + (cy - ay) * dy) / seg2;
            t = Math.min(Math.max(t, 0), 1);
            ex = cx - (ax + t * dx);
            ey = cy - (ay + t * dy);
          }
          if (ex * ex + ey * ey <= r2) grid[py * size + px] = 1;
        }
      }
    }
  }
  return fitToFrame(grid, size, size, false);
}
