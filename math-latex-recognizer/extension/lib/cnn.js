// Dependency-free inference engine for the exported HASYv2 CNN.
//
// Runs the network from extension/model/ (written by
// training/export_web_model.py): 3x3 "same" convolutions with batch-norm
// already folded in, ReLU, 2x2 max-pooling, dense layers and softmax.
// Activations are stored channels-last (index = (y*W + x)*C + c), the same
// layout Keras flattens, so the dense weights apply unchanged.

const FORMAT = "hasy-cnn-js-v1";

function conv3x3(input, H, W, cin, kernel, bias, cout, relu) {
  const out = new Float32Array(H * W * cout);
  const acc = new Float64Array(cout);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      for (let o = 0; o < cout; o++) acc[o] = bias[o];
      for (let ky = 0; ky < 3; ky++) {
        const iy = y + ky - 1;
        if (iy < 0 || iy >= H) continue;
        for (let kx = 0; kx < 3; kx++) {
          const ix = x + kx - 1;
          if (ix < 0 || ix >= W) continue;
          const inBase = (iy * W + ix) * cin;
          const kBase = (ky * 3 + kx) * cin * cout;
          for (let c = 0; c < cin; c++) {
            const v = input[inBase + c];
            if (v === 0) continue; // inputs and post-ReLU activations are sparse
            const wBase = kBase + c * cout;
            for (let o = 0; o < cout; o++) acc[o] += v * kernel[wBase + o];
          }
        }
      }
      const outBase = (y * W + x) * cout;
      for (let o = 0; o < cout; o++) out[outBase + o] = relu && acc[o] < 0 ? 0 : acc[o];
    }
  }
  return out;
}

function maxPool2x2(input, H, W, C) {
  const h = H >> 1;
  const w = W >> 1;
  const out = new Float32Array(h * w * C);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < C; c++) {
        const a = input[((2 * y) * W + 2 * x) * C + c];
        const b = input[((2 * y) * W + 2 * x + 1) * C + c];
        const d = input[((2 * y + 1) * W + 2 * x) * C + c];
        const e = input[((2 * y + 1) * W + 2 * x + 1) * C + c];
        out[(y * w + x) * C + c] = Math.max(a, b, d, e);
      }
    }
  }
  return out;
}

function dense(input, kernel, bias, nIn, nOut, activation) {
  const acc = new Float64Array(nOut);
  for (let o = 0; o < nOut; o++) acc[o] = bias[o];
  for (let i = 0; i < nIn; i++) {
    const v = input[i];
    if (v === 0) continue;
    const base = i * nOut;
    for (let o = 0; o < nOut; o++) acc[o] += v * kernel[base + o];
  }
  if (activation === "relu") {
    for (let o = 0; o < nOut; o++) if (acc[o] < 0) acc[o] = 0;
  } else if (activation === "softmax") {
    let max = -Infinity;
    for (let o = 0; o < nOut; o++) if (acc[o] > max) max = acc[o];
    let sum = 0;
    for (let o = 0; o < nOut; o++) {
      acc[o] = Math.exp(acc[o] - max);
      sum += acc[o];
    }
    for (let o = 0; o < nOut; o++) acc[o] /= sum;
  }
  return acc;
}

export class SymbolCNN {
  /** meta: parsed model.json; weights: ArrayBuffer of weights.bin. */
  constructor(meta, weights) {
    if (meta.format !== FORMAT) throw new Error(`unsupported model format ${meta.format}`);
    const all = new Float32Array(weights);
    const view = (ref) => {
      if (ref.offset + ref.length > all.length) throw new Error("weights.bin is truncated");
      return all.subarray(ref.offset, ref.offset + ref.length);
    };
    this.size = meta.img_size;
    this.version = meta.version;
    this.classes = meta.classes;
    this.layers = meta.layers.map((l) =>
      l.kernel ? { ...l, kernel: view(l.kernel), bias: view(l.bias) } : { ...l }
    );
    const last = this.layers[this.layers.length - 1];
    if (last.type !== "dense" || last.out_features !== this.classes.length || last.activation !== "softmax") {
      throw new Error("model output does not match its class table");
    }
  }

  /** Loads model.json + weights.bin from a base URL (e.g. chrome.runtime.getURL("model/")). */
  static async load(baseUrl) {
    const [metaRes, binRes] = await Promise.all([fetch(baseUrl + "model.json"), fetch(baseUrl + "weights.bin")]);
    if (!metaRes.ok || !binRes.ok) throw new Error("could not load the model files");
    return new SymbolCNN(await metaRes.json(), await binRes.arrayBuffer());
  }

  /** x: Float32Array(size*size) of 0/1 (ink = 1). Returns class probabilities. */
  predict(x) {
    if (x.length !== this.size * this.size) throw new Error(`expected ${this.size * this.size} inputs`);
    let a = x;
    let H = this.size;
    let W = this.size;
    let C = 1;
    for (const l of this.layers) {
      if (l.type === "conv2d") {
        a = conv3x3(a, H, W, C, l.kernel, l.bias, l.out_channels, l.relu);
        C = l.out_channels;
      } else if (l.type === "maxpool2d") {
        a = maxPool2x2(a, H, W, C);
        H >>= 1;
        W >>= 1;
      } else if (l.type === "flatten") {
        C = H * W * C;
        H = 1;
        W = 1;
      } else if (l.type === "dense") {
        a = dense(a, l.kernel, l.bias, l.in_features, l.out_features, l.activation);
        C = l.out_features;
      } else {
        throw new Error(`unknown layer type ${l.type}`);
      }
    }
    return a;
  }

  /** Top-k candidates as {latex, name, unicode, probability}, best first. */
  topK(x, k = 5) {
    const probs = this.predict(x);
    return Array.from(probs.keys())
      .sort((i, j) => probs[j] - probs[i])
      .slice(0, k)
      .map((i) => ({ ...this.classes[i], probability: probs[i] }));
  }
}
