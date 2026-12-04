// Runs the extension's JS preprocessing + CNN on inputs from stdin (JSON) and
// prints the results as JSON. Driven by tests/test_js_parity.py.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { renderStrokes, preprocessRGBA } from "../../extension/lib/preprocess.js";
import { SymbolCNN } from "../../extension/lib/cnn.js";

const input = JSON.parse(readFileSync(0, "utf8"));
const bitString = (x) => Array.from(x, (v) => (v ? "1" : "0")).join("");
const attempt = (fn) => {
  try {
    return bitString(fn());
  } catch (err) {
    return { error: err.name === "EmptyInputError" ? "EmptyInputError" : "Error" };
  }
};

const output = {
  strokes: input.strokes.map((s) => attempt(() => renderStrokes(s))),
  rgba: input.rgba.map((c) => attempt(() => preprocessRGBA(Buffer.from(c.data, "base64"), c.h, c.w))),
  probs: [],
};

if (input.model_dir) {
  const meta = JSON.parse(readFileSync(join(input.model_dir, "model.json"), "utf8"));
  const bin = readFileSync(join(input.model_dir, "weights.bin"));
  const model = new SymbolCNN(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  output.version = model.version;
  output.probs = input.model_inputs.map((bits) => Array.from(model.predict(Float32Array.from(bits, Number))));
}
process.stdout.write(JSON.stringify(output));
