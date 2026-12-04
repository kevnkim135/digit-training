"""Trains the from-scratch pure-Python MLP on the same HASYv2 split as the CNN.

This is the framework-free baseline: the network, backprop and SGD live in
latex_recognizer/mlp.py with no NumPy/TensorFlow in the math. NumPy is only
used here to load and split the data.

Usage (from math-latex-recognizer/):
    python -m training.train_mlp [--epochs 10]

Outputs: models/mlp_weights.json, models/mlp_metrics.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from latex_recognizer.dataset import DEFAULT_DATA_DIR, load_hasy, stratified_split
from latex_recognizer.mlp import NeuralNetwork
from latex_recognizer.preprocessing import IMG_SIZE
from latex_recognizer.symbols import NUM_CLASSES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
IN_DIM = IMG_SIZE * IMG_SIZE
HID1, HID2 = 256, 128


def to_lists(X) -> list[list[float]]:
    return [row.reshape(-1).astype(float).tolist() for row in X]


def accuracy(model: NeuralNetwork, X: list[list[float]], y: list[int]) -> float:
    return sum(model.predict(x) == t for x, t in zip(X, y, strict=True)) / len(y)


def load_split(data_dir: Path, seed: int, max_per_class: int):
    data = load_hasy(data_dir, max_per_class=max_per_class, seed=seed)
    tr, va, te = stratified_split(data.y, seed=seed)
    return {
        name: (to_lists(data.X[idx]), [int(v) for v in data.y[idx]])
        for name, idx in (("train", tr), ("val", va), ("test", te))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--max-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = load_split(args.data_dir, args.seed, args.max_per_class)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    print(f"Classes: {NUM_CLASSES} | train={len(y_train)} val={len(y_val)} test={len(y_test)}")

    model = NeuralNetwork(in_dim=IN_DIM, hid1_dim=HID1, hid2_dim=HID2, out_dim=NUM_CLASSES, seed=args.seed)
    rng = random.Random(args.seed)
    order = list(range(len(y_train)))
    history = []
    best_val, best_epoch = -1.0, 0
    weights_path = MODELS_DIR / "mlp_weights.json"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        rng.shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            model.zero_grad()
            for i in batch:
                probs = model.forward(X_train[i])
                total_loss += model.compute_loss(probs, y_train[i])
                model.backward(y_train[i])
            model.step(lr=args.lr, batch_size=len(batch))
        val_acc = accuracy(model, X_val, y_val)
        history.append({"epoch": epoch, "loss": total_loss / len(order), "val_accuracy": val_acc})
        print(
            f"Epoch {epoch:2d}/{args.epochs} | loss {total_loss / len(order):.4f} | "
            f"val acc {val_acc:.2%} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if val_acc > best_val:  # keep the best-on-validation weights (early-stopping style)
            best_val, best_epoch = val_acc, epoch
            model.save_weights(str(weights_path))

    model.load_weights(str(weights_path))
    test_acc = accuracy(model, X_test, y_test)
    metrics = {
        "model": "pure_python_mlp",
        "architecture": f"{IN_DIM}-{HID1}-{HID2}-{NUM_CLASSES} (ReLU, softmax)",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "num_classes": NUM_CLASSES,
        "test_accuracy": round(test_acc, 4),
        "validation_accuracy": round(best_val, 4),
        "best_epoch": best_epoch,
        "epochs_run": args.epochs,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "hyperparameters": {"lr": args.lr, "batch_size": args.batch_size, "seed": args.seed},
        "seconds": round(time.time() - t_start, 1),
        "history": history,
    }
    (MODELS_DIR / "mlp_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print("\n============ Pure-Python MLP results ============")
    print(f"Classes:             {NUM_CLASSES}")
    print(f"Validation accuracy: {best_val:.2%} (epoch {best_epoch})")
    print(f"Test accuracy:       {test_acc:.2%}")


if __name__ == "__main__":
    main()
