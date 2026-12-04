"""Re-evaluates the saved models on the held-out HASYv2 test split.

Usage (from math-latex-recognizer/):
    python -m training.evaluate            # CNN (the exact TFLite file the API serves)
    python -m training.evaluate --mlp      # pure-Python MLP baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from latex_recognizer.dataset import DEFAULT_DATA_DIR, load_hasy, stratified_split
from latex_recognizer.symbols import NUM_CLASSES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mlp", action="store_true", help="evaluate the pure-Python MLP instead of the CNN")
    parser.add_argument("--max-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_hasy(args.data_dir, max_per_class=args.max_per_class, seed=args.seed)
    _, _, te = stratified_split(data.y, seed=args.seed)
    X, y = data.X[te], data.y[te]

    if args.mlp:
        from latex_recognizer.mlp import NeuralNetwork
        from training.train_mlp import HID1, HID2, IN_DIM

        model = NeuralNetwork(in_dim=IN_DIM, hid1_dim=HID1, hid2_dim=HID2, out_dim=NUM_CLASSES)
        model.load_weights(str(MODELS_DIR / "mlp_weights.json"))
        pred = np.array([model.predict(x.reshape(-1).astype(float).tolist()) for x in X])
        name = "Pure-Python MLP"
    else:
        from training.train_cnn import tflite_predict

        probs = tflite_predict((MODELS_DIR / "hasy_cnn.tflite").read_bytes(), X)
        pred = probs.argmax(axis=1)
        name = "CNN (TFLite)"

    print(f"{name}: test accuracy {np.mean(pred == y):.2%} on {len(y)} samples, {NUM_CLASSES} classes")


if __name__ == "__main__":
    main()
