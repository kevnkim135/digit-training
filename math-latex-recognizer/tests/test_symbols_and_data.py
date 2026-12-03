import json

import numpy as np
import pytest

from app.config import MODELS_DIR
from latex_recognizer.dataset import stratified_split
from latex_recognizer.symbols import NUM_CLASSES, SYMBOLS, hasy_label_to_class, labels_payload


def test_latex_strings_are_unique():
    latex = [s.latex for s in SYMBOLS]
    assert len(latex) == len(set(latex))


def test_hasy_labels_map_to_exactly_one_class():
    mapping = hasy_label_to_class()  # raises on duplicates
    assert set(mapping.values()) == set(range(NUM_CLASSES))


def test_saved_labels_match_code():
    """Reordering SYMBOLS without retraining would silently mislabel predictions."""
    path = MODELS_DIR / "labels.json"
    if not path.exists():
        pytest.skip("trained model not present")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["classes"] == labels_payload()


def test_stratified_split_covers_every_class_without_overlap():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(7), rng.integers(3, 300, size=7))
    tr, va, te = stratified_split(y, seed=1)
    all_idx = np.concatenate([tr, va, te])
    assert len(all_idx) == len(y) == len(set(all_idx.tolist()))
    for part in (tr, va, te):
        assert set(y[part]) == set(range(7))


def test_stratified_split_is_reproducible():
    y = np.repeat(np.arange(5), 50)
    a = stratified_split(y, seed=3)
    b = stratified_split(y, seed=3)
    for pa, pb in zip(a, b, strict=True):
        np.testing.assert_array_equal(pa, pb)


def test_stratified_split_rejects_tiny_classes():
    with pytest.raises(ValueError):
        stratified_split(np.array([0, 0, 1, 1, 1]))
