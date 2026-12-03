"""Trains the HASYv2 symbol CNN and exports the serving artifacts.

Usage (from math-latex-recognizer/):
    python -m training.train_cnn [--epochs 40] [--data-dir data]

Outputs in models/:
    hasy_cnn.keras        full Keras model (for further training / inspection)
    hasy_cnn.tflite       float32 TFLite model used by the API server
    labels.json           class index -> {latex, name, unicode}
    metrics.json          test/val accuracy, per-class accuracy, confusions
    history.json          per-epoch loss/accuracy
    training_curves.png   loss and accuracy curves
and the in-browser copy for the Chrome extension in extension/model/
(see training/export_web_model.py; skip with --no-web-export).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from latex_recognizer.dataset import DEFAULT_DATA_DIR, load_hasy, stratified_split  # noqa: E402
from latex_recognizer.preprocessing import IMG_SIZE  # noqa: E402
from latex_recognizer.symbols import NUM_CLASSES, SYMBOLS, labels_payload  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def build_model(num_classes: int) -> keras.Model:
    def block(x, filters):
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.BatchNormalization()(x)
        return keras.layers.ReLU()(x)

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    x = block(inputs, 32)
    x = block(x, 32)
    x = keras.layers.MaxPooling2D()(x)  # 16x16
    x = keras.layers.Dropout(0.2)(x)
    x = block(x, 64)
    x = block(x, 64)
    x = keras.layers.MaxPooling2D()(x)  # 8x8
    x = keras.layers.Dropout(0.25)(x)
    x = block(x, 128)
    x = keras.layers.MaxPooling2D()(x)  # 4x4
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dropout(0.5)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="hasy_cnn")


def make_augmenter() -> keras.Sequential:
    # Small geometric jitter only: flips are excluded on purpose (they would
    # turn \subset into \supset, \lfloor into \rfloor, \top into \bot, ...).
    return keras.Sequential(
        [
            keras.layers.RandomRotation(0.03, fill_mode="constant"),  # about +/-11 degrees
            keras.layers.RandomTranslation(0.06, 0.06, fill_mode="constant"),
            keras.layers.RandomZoom((-0.08, 0.08), fill_mode="constant"),
        ],
        name="augment",
    )


def make_dataset(X, y, batch_size, augmenter=None, shuffle=False, seed=42):
    ds = tf.data.Dataset.from_tensor_slices((X[..., None].astype("float32"), y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if augmenter is not None:

        def aug(xb, yb):
            # Random 1-px stroke thickening covers pens / brush sizes thicker than HASY's.
            thick = tf.nn.max_pool2d(xb, ksize=2, strides=1, padding="SAME")
            pick = tf.random.uniform((tf.shape(xb)[0], 1, 1, 1)) < 0.25
            xb = tf.where(pick, thick, xb)
            xb = augmenter(xb, training=True)
            # Re-binarise: the model only ever sees exact 0/1 pixels at inference.
            return tf.cast(xb > 0.5, tf.float32), yb

        ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y[:, None]).any(axis=1).mean())


def evaluate_probs(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)
    support = confusion.sum(axis=1)
    per_class = {
        SYMBOLS[i].latex: {
            "accuracy": round(float(confusion[i, i] / support[i]), 4) if support[i] else None,
            "support": int(support[i]),
        }
        for i in range(NUM_CLASSES)
    }
    off = confusion.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:10]
    confusions = [
        {"true": SYMBOLS[t].latex, "predicted": SYMBOLS[p].latex, "count": int(off[t, p])}
        for t, p in pairs
        if off[t, p] > 0
    ]
    recalls = [v["accuracy"] for v in per_class.values() if v["accuracy"] is not None]
    return {
        "accuracy": round(float((pred == y).mean()), 4),
        "top3_accuracy": round(topk_accuracy(probs, y, 3), 4),
        "top5_accuracy": round(topk_accuracy(probs, y, 5), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "samples": int(len(y)),
        "per_class": per_class,
        "top_confusions": confusions,
    }


def tflite_predict(tflite_bytes: bytes, X: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_content=tflite_bytes)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.resize_tensor_input(inp["index"], [len(X), IMG_SIZE, IMG_SIZE, 1])
    interp.allocate_tensors()
    interp.set_tensor(inp["index"], X[..., None].astype(np.float32))
    interp.invoke()
    return interp.get_tensor(out["index"])


def save_curves(history: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="validation")
    ax1.set(title="Loss (cross-entropy)", xlabel="epoch")
    ax2.plot(epochs, history["accuracy"], label="train")
    ax2.plot(epochs, history["val_accuracy"], label="validation")
    ax2.set(title="Accuracy", xlabel="epoch")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-web-export", action="store_true", help="don't update extension/model/")
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = load_hasy(args.data_dir, max_per_class=args.max_per_class, seed=args.seed)
    tr, va, te = stratified_split(data.y, seed=args.seed)
    print(f"Loaded {len(data.y)} images across {NUM_CLASSES} classes in {time.time() - t0:.1f}s")
    print(f"Split: train={len(tr)} val={len(va)} test={len(te)}")

    counts = np.bincount(data.y[tr], minlength=NUM_CLASSES)
    class_weight = {i: float(len(tr) / (NUM_CLASSES * c)) for i, c in enumerate(counts)}

    model = build_model(NUM_CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    train_ds = make_dataset(data.X[tr], data.y[tr], args.batch_size, make_augmenter(), shuffle=True, seed=args.seed)
    val_ds = make_dataset(data.X[va], data.y[va], args.batch_size)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    t1 = time.time()
    hist = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight, callbacks=callbacks, verbose=2
    )
    train_seconds = time.time() - t1
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    val_probs = model.predict(data.X[va][..., None].astype("float32"), verbose=0)
    test_probs = model.predict(data.X[te][..., None].astype("float32"), verbose=0)
    val_metrics = evaluate_probs(val_probs, data.y[va])
    test_metrics = evaluate_probs(test_probs, data.y[te])

    # Export and verify the exact artifact the server will load.
    model.save(args.out_dir / "hasy_cnn.keras")
    tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    (args.out_dir / "hasy_cnn.tflite").write_bytes(tflite_bytes)
    tfl_probs = tflite_predict(tflite_bytes, data.X[te])
    agreement = float((tfl_probs.argmax(1) == test_probs.argmax(1)).mean())
    max_diff = float(np.abs(tfl_probs - test_probs).max())
    if agreement < 0.999:
        raise RuntimeError(f"TFLite export disagrees with Keras on {1 - agreement:.2%} of test samples")

    labels = {"img_size": IMG_SIZE, "classes": labels_payload()}
    (args.out_dir / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")

    if not args.no_web_export:
        from training.export_web_model import export as export_web_model

        export_web_model(model, check_inputs=data.X[te][:256].astype(np.float32))

    best_epoch = int(np.argmax(history["val_accuracy"])) + 1
    metrics = {
        "model": "hasy_cnn",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "num_classes": NUM_CLASSES,
        "dataset": {
            "source": "HASYv2 (curated discrete-math / set-theory subset)",
            "total_samples": int(len(data.y)),
            "train": int(len(tr)),
            "val": int(len(va)),
            "test": int(len(te)),
            "split": f"stratified random 80/10/10, seed={args.seed}",
            "max_per_class": args.max_per_class,
        },
        "test": test_metrics,
        "validation": {k: v for k, v in val_metrics.items() if k not in ("per_class", "top_confusions")},
        "training": {
            "epochs_run": len(history["loss"]),
            "best_epoch": best_epoch,
            "seconds": round(train_seconds, 1),
            "parameters": int(model.count_params()),
            "tensorflow": tf.__version__,
            "python": platform.python_version(),
        },
        "tflite_export": {
            "size_bytes": len(tflite_bytes),
            "top1_agreement_with_keras": round(agreement, 6),
            "max_abs_prob_diff": max_diff,
        },
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    save_curves(history, args.out_dir / "training_curves.png")

    print("\n================ HASYv2 CNN results ================")
    print(f"Classes:              {NUM_CLASSES}")
    print(f"Validation accuracy:  {val_metrics['accuracy']:.2%}")
    print(f"Test accuracy:        {test_metrics['accuracy']:.2%}")
    print(f"Test top-3 accuracy:  {test_metrics['top3_accuracy']:.2%}")
    print(f"Test top-5 accuracy:  {test_metrics['top5_accuracy']:.2%}")
    print(f"TFLite agreement:     {agreement:.4%} (max prob diff {max_diff:.2e})")
    print(f"Artifacts written to  {args.out_dir}")


if __name__ == "__main__":
    main()
