"""Runtime configuration, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class Settings:
    model_path: Path = MODELS_DIR / "hasy_cnn.tflite"
    labels_path: Path = MODELS_DIR / "labels.json"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model_path=Path(os.environ.get("MODEL_PATH", cls.model_path)),
            labels_path=Path(os.environ.get("LABELS_PATH", cls.labels_path)),
            log_level=os.environ.get("LOG_LEVEL", cls.log_level).upper(),
        )
