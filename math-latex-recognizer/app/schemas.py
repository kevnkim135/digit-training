"""Request / response models for the HTTP API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, model_validator

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Point = tuple[FiniteFloat, FiniteFloat]

MAX_STROKES = 200
MAX_POINTS = 20_000
MAX_IMAGE_CHARS = 3_000_000  # ~2.2 MB of base64-encoded image data


class PredictRequest(BaseModel):
    strokes: list[list[Point]] | None = Field(
        default=None,
        max_length=MAX_STROKES,
        description="Pen strokes as lists of [x, y] points (any coordinate scale).",
    )
    image: str | None = Field(
        default=None,
        max_length=MAX_IMAGE_CHARS,
        description="Base64-encoded PNG/JPEG/WebP, optionally as a data: URL.",
    )
    top_k: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def exactly_one_input(self) -> PredictRequest:
        if (self.strokes is None) == (self.image is None):
            raise ValueError("provide exactly one of 'strokes' or 'image'")
        if self.strokes is not None and sum(len(s) for s in self.strokes) > MAX_POINTS:
            raise ValueError(f"too many points (max {MAX_POINTS})")
        return self


class Candidate(BaseModel):
    latex: str
    name: str
    unicode: str
    probability: float


class PredictResponse(BaseModel):
    latex: str
    docs_latex: str = Field(description="Copy-ready Google Docs auto-LaTeX, e.g. '$$ \\in $$'")
    candidates: list[Candidate]
    model_version: str
    latency_ms: float
    input_preview: str = Field(description="PNG data URL of the 32x32 image the model saw")


class SymbolOut(BaseModel):
    index: int
    latex: str
    name: str
    unicode: str
