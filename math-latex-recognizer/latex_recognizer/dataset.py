"""HASYv2 loading and a reproducible stratified train/val/test split.

The HASYv2 CSV is grouped by symbol, so taking the first N rows and splitting
80/20 by position (what the original loader did) puts whole classes in the
test set that never appear in training. ``stratified_split`` shuffles within
each class so every class is represented in every split at the same ratio.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocessing import IMG_SIZE, preprocess_image
from .symbols import hasy_label_to_class

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class HasyData:
    X: np.ndarray  # (N, 32, 32) uint8 in {0, 1}, ink = 1
    y: np.ndarray  # (N,) int64 class indices into SYMBOLS
    user_ids: np.ndarray  # (N,) writer ids, kept for analysis


def load_hasy(
    data_dir: Path = DEFAULT_DATA_DIR,
    max_per_class: int | None = 2000,
    seed: int = 42,
) -> HasyData:
    """Loads the curated symbol subset of HASYv2 from ``data_dir``.

    ``data_dir`` is where the HASYv2 archive was extracted: it must contain
    the ``hasy-data/`` image folder and the label CSV, either as
    ``hasy-data-labels.csv`` (official archive) or ``hasy-data/hasy-data.csv``.
    Image paths in the CSV are relative to ``data_dir``.
    ``max_per_class`` caps very frequent classes (e.g. ``\\sum`` has 3,400
    samples, ``>`` has 101) so they don't dominate training.
    """
    data_dir = Path(data_dir)
    candidates = [data_dir / "hasy-data" / "hasy-data.csv", data_dir / "hasy-data-labels.csv"]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            f"HASYv2 labels not found (looked for {', '.join(map(str, candidates))}). "
            f"Download HASYv2 from https://zenodo.org/records/259444 and extract it into {data_dir}/."
        )

    label_to_class = hasy_label_to_class()
    by_class: dict[int, list[tuple[str, str]]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = label_to_class.get(row["latex"])
            if cls is not None:
                by_class.setdefault(cls, []).append((row["path"], row["user_id"]))

    rng = np.random.default_rng(seed)
    selected: list[tuple[str, str, int]] = []
    for cls in sorted(by_class):
        items = by_class[cls]
        if max_per_class is not None and len(items) > max_per_class:
            keep = rng.choice(len(items), size=max_per_class, replace=False)
            items = [items[i] for i in sorted(keep)]
        selected.extend((path, user, cls) for path, user in items)

    X = np.empty((len(selected), IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    for i, (path, _, _) in enumerate(selected):
        with Image.open(data_dir / path) as img:
            X[i] = preprocess_image(img).astype(np.uint8)
    y = np.array([cls for _, _, cls in selected], dtype=np.int64)
    users = np.array([user for _, user, _ in selected])
    return HasyData(X=X, y=y, user_ids=users)


def stratified_split(
    y: np.ndarray, val_frac: float = 0.1, test_frac: float = 0.1, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns shuffled (train, val, test) index arrays with each class split
    in the same proportions. Every class gets at least one val and one test
    sample, so it needs at least 3 samples."""
    if val_frac <= 0 or test_frac <= 0 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be positive and sum to < 1")
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        if len(idx) < 3:
            raise ValueError(f"class {cls} has {len(idx)} samples; need at least 3")
        rng.shuffle(idx)
        n_test = max(1, round(len(idx) * test_frac))
        n_val = max(1, round(len(idx) * val_frac))
        test.append(idx[:n_test])
        val.append(idx[n_test : n_test + n_val])
        train.append(idx[n_test + n_val :])
    return tuple(rng.permutation(np.concatenate(parts)) for parts in (train, val, test))  # type: ignore[return-value]
