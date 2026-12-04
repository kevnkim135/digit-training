"""Shared fixtures."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.classifier import SymbolClassifier
from app.config import MODELS_DIR, Settings
from app.main import create_app

MODEL_PATH = MODELS_DIR / "hasy_cnn.tflite"
LABELS_PATH = MODELS_DIR / "labels.json"


@pytest.fixture(scope="session")
def classifier() -> SymbolClassifier:
    if not MODEL_PATH.exists():
        pytest.skip("trained model not present; run python -m training.train_cnn")
    return SymbolClassifier(MODEL_PATH, LABELS_PATH)


@pytest.fixture
def client(classifier):
    with TestClient(create_app(settings=Settings(), classifier=classifier)) as c:
        yield c
