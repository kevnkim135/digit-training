"""TFLite inference wrapper for the HASYv2 symbol CNN."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from latex_recognizer.preprocessing import IMG_SIZE


@dataclass(frozen=True)
class SymbolClass:
    latex: str
    name: str
    unicode: str


class SymbolClassifier:
    """Loads ``hasy_cnn.tflite`` + ``labels.json`` and returns class probabilities.

    The TFLite interpreter is not thread-safe and FastAPI runs sync endpoints
    in a thread pool, so ``predict`` is serialised with a lock (one inference
    takes well under a millisecond, so this is not a bottleneck).
    """

    def __init__(self, model_path: Path, labels_path: Path) -> None:
        from ai_edge_litert.interpreter import Interpreter

        labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        if labels.get("img_size") != IMG_SIZE:
            raise ValueError(f"labels.json img_size {labels.get('img_size')} != preprocessing IMG_SIZE {IMG_SIZE}")
        self.classes = [SymbolClass(**c) for c in labels["classes"]]

        model_bytes = Path(model_path).read_bytes()
        # Content hash as the version: retraining automatically invalidates caches.
        self.version = hashlib.sha256(model_bytes).hexdigest()[:12]
        self._interpreter = Interpreter(model_content=model_bytes, num_threads=1)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]
        expected_input = [1, IMG_SIZE, IMG_SIZE, 1]
        if list(self._input["shape"]) != expected_input:
            raise ValueError(f"model input shape {list(self._input['shape'])} != {expected_input}")
        if int(self._output["shape"][-1]) != len(self.classes):
            raise ValueError(f"model has {self._output['shape'][-1]} outputs but labels.json has {len(self.classes)}")
        self._lock = threading.Lock()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """``x``: (32, 32) float32 in {0, 1}, ink = 1. Returns (num_classes,) probabilities."""
        batch = x.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype(np.float32)
        with self._lock:
            self._interpreter.set_tensor(self._input["index"], batch)
            self._interpreter.invoke()
            return self._interpreter.get_tensor(self._output["index"])[0].copy()
