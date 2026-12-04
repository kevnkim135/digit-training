"""Exports the trained Keras CNN for the in-browser (JavaScript) inference engine.

The Chrome extension runs the network with a small dependency-free JS engine
(extension/lib/cnn.js). This script converts the Keras model into:

    extension/model/model.json   layer list, class table, offsets into weights.bin
    extension/model/weights.bin  float32 little-endian parameters

BatchNormalization layers are folded into the preceding convolution
(w' = w * gamma / sqrt(var + eps), b' = beta - mean * gamma / sqrt(var + eps)),
and a NumPy implementation of the folded network is checked against Keras
before anything is written.

Usage (from math-latex-recognizer/):
    python -m training.export_web_model [--keras models/hasy_cnn.keras]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from latex_recognizer.preprocessing import IMG_SIZE
from latex_recognizer.symbols import labels_payload

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KERAS = ROOT / "models" / "hasy_cnn.keras"
EXTENSION_MODEL_DIR = ROOT / "extension" / "model"


def fold_layers(model) -> list[dict]:
    """Walks the Keras model and returns inference ops with BN folded in."""
    from tensorflow import keras

    ops: list[dict] = []
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer | keras.layers.Dropout):
            continue
        if isinstance(layer, keras.layers.Conv2D):
            cfg = layer.get_config()
            if (
                tuple(cfg["kernel_size"]) != (3, 3)
                or tuple(cfg["strides"]) != (1, 1)
                or cfg["padding"] != "same"
                or tuple(cfg["dilation_rate"]) != (1, 1)
                or cfg["activation"] != "linear"
            ):
                raise ValueError(f"unsupported Conv2D config in {layer.name}")
            weights = layer.get_weights()
            kernel = weights[0].astype(np.float64)  # (3, 3, cin, cout)
            bias = weights[1].astype(np.float64) if cfg["use_bias"] else np.zeros(kernel.shape[-1])
            ops.append({"type": "conv2d", "kernel": kernel, "bias": bias, "relu": False})
        elif isinstance(layer, keras.layers.BatchNormalization):
            prev = ops[-1] if ops else None
            if prev is None or prev["type"] != "conv2d" or prev["relu"]:
                raise ValueError(f"{layer.name} must directly follow a Conv2D")
            gamma, beta, mean, var = (w.astype(np.float64) for w in layer.get_weights())
            s = gamma / np.sqrt(var + layer.epsilon)
            prev["kernel"] = prev["kernel"] * s
            prev["bias"] = (prev["bias"] - mean) * s + beta
        elif isinstance(layer, keras.layers.ReLU):
            ops[-1]["relu"] = True
        elif isinstance(layer, keras.layers.MaxPooling2D):
            cfg = layer.get_config()
            if tuple(cfg["pool_size"]) != (2, 2) or tuple(cfg["strides"]) != (2, 2) or cfg["padding"] != "valid":
                raise ValueError(f"unsupported MaxPooling2D config in {layer.name}")
            ops.append({"type": "maxpool2d"})
        elif isinstance(layer, keras.layers.Flatten):
            ops.append({"type": "flatten"})
        elif isinstance(layer, keras.layers.Dense):
            activation = layer.get_config()["activation"]
            if activation not in ("relu", "softmax", "linear"):
                raise ValueError(f"unsupported activation {activation} in {layer.name}")
            kernel, bias = (w.astype(np.float64) for w in layer.get_weights())
            ops.append({"type": "dense", "kernel": kernel, "bias": bias, "activation": activation})
        else:
            raise ValueError(f"unsupported layer {layer.name} ({type(layer).__name__})")
    return ops


def numpy_forward(ops: list[dict], x: np.ndarray) -> np.ndarray:
    """Reference forward pass of the folded ops (batch of (N, 32, 32) inputs)."""
    a = x[..., None].astype(np.float64)  # NHWC
    for op in ops:
        if op["type"] == "conv2d":
            n, h, w, _ = a.shape
            padded = np.pad(a, ((0, 0), (1, 1), (1, 1), (0, 0)))
            out = np.zeros((n, h, w, op["kernel"].shape[-1]))
            for ky in range(3):
                for kx in range(3):
                    out += padded[:, ky : ky + h, kx : kx + w, :] @ op["kernel"][ky, kx]
            a = out + op["bias"]
            if op["relu"]:
                a = np.maximum(a, 0.0)
        elif op["type"] == "maxpool2d":
            n, h, w, c = a.shape
            a = a.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))
        elif op["type"] == "flatten":
            a = a.reshape(a.shape[0], -1)
        else:
            a = a @ op["kernel"] + op["bias"]
            if op["activation"] == "relu":
                a = np.maximum(a, 0.0)
            elif op["activation"] == "softmax":
                e = np.exp(a - a.max(axis=1, keepdims=True))
                a = e / e.sum(axis=1, keepdims=True)
    return a


def export(model, out_dir: Path = EXTENSION_MODEL_DIR, check_inputs: np.ndarray | None = None) -> dict:
    ops = fold_layers(model)

    # Verify the folded network reproduces Keras before writing anything.
    if check_inputs is None:
        rng = np.random.default_rng(0)
        check_inputs = (rng.random((64, IMG_SIZE, IMG_SIZE)) < 0.15).astype(np.float32)
    keras_probs = model.predict(check_inputs[..., None].astype(np.float32), verbose=0)
    max_diff = float(np.abs(numpy_forward(ops, check_inputs) - keras_probs).max())
    if max_diff > 1e-4:
        raise RuntimeError(f"folded network differs from Keras by {max_diff:.2e}")

    blobs: list[np.ndarray] = []
    offset = 0

    def add(arr: np.ndarray) -> dict:
        nonlocal offset
        flat = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        blobs.append(flat)
        ref = {"offset": offset, "length": int(flat.size)}
        offset += flat.size
        return ref

    layers = []
    for op in ops:
        if op["type"] == "conv2d":
            _, _, cin, cout = op["kernel"].shape
            layers.append(
                {
                    "type": "conv2d",
                    "in_channels": int(cin),
                    "out_channels": int(cout),
                    "relu": op["relu"],
                    "kernel": add(op["kernel"]),  # (ky, kx, cin, cout) row-major
                    "bias": add(op["bias"]),
                }
            )
        elif op["type"] == "dense":
            n_in, n_out = op["kernel"].shape
            layers.append(
                {
                    "type": "dense",
                    "in_features": int(n_in),
                    "out_features": int(n_out),
                    "activation": op["activation"],
                    "kernel": add(op["kernel"]),  # (in, out) row-major
                    "bias": add(op["bias"]),
                }
            )
        else:
            layers.append({"type": op["type"]})

    weights = np.concatenate(blobs).astype("<f4").tobytes()
    meta = {
        "format": "hasy-cnn-js-v1",
        "img_size": IMG_SIZE,
        "version": hashlib.sha256(weights).hexdigest()[:12],
        "classes": labels_payload(),
        "layers": layers,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights.bin").write_bytes(weights)
    (out_dir / "model.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported web model to {out_dir} ({len(weights) / 1e6:.2f} MB, folded-vs-Keras max diff {max_diff:.1e})")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keras", type=Path, default=DEFAULT_KERAS)
    parser.add_argument("--out-dir", type=Path, default=EXTENSION_MODEL_DIR)
    args = parser.parse_args()

    from tensorflow import keras

    export(keras.models.load_model(args.keras), args.out_dir)


if __name__ == "__main__":
    main()
