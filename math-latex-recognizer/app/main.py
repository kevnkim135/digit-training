"""FastAPI backend: handwritten math symbol -> LaTeX.

Serves the web drawing page and the JSON API used by both the page and the
Chrome extension. Run locally (from math-latex-recognizer/):

    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from latex_recognizer.preprocessing import EmptyInputError, preprocess_image, render_strokes

from .classifier import SymbolClassifier
from .config import Settings
from .schemas import Candidate, PredictRequest, PredictResponse, SymbolOut

log = logging.getLogger("latex_recognizer.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"

router = APIRouter()


def decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        _, _, data = data.partition(",")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image is not valid base64") from exc
    return Image.open(io.BytesIO(raw))


def preview_png(x: np.ndarray) -> str:
    img = Image.fromarray(((1.0 - x) * 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@router.get("/healthz")
def healthz(request: Request) -> dict:
    """Used by the extension to check that the backend is running."""
    return {"status": "ok", "model_version": request.app.state.classifier.version}


@router.get("/api/v1/symbols", response_model=list[SymbolOut])
def symbols(request: Request) -> list[SymbolOut]:
    return [
        SymbolOut(index=i, latex=c.latex, name=c.name, unicode=c.unicode)
        for i, c in enumerate(request.app.state.classifier.classes)
    ]


@router.post("/api/v1/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    classifier: SymbolClassifier = request.app.state.classifier

    try:
        if body.strokes is not None:
            x = render_strokes(body.strokes)
        else:
            x = preprocess_image(decode_image(body.image))
    except EmptyInputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        # OSError covers PIL.UnidentifiedImageError and truncated files.
        raise HTTPException(422, f"could not read input: {exc}") from exc

    probs = classifier.predict(x)
    candidates = []
    for idx in np.argsort(-probs)[: body.top_k]:
        c = classifier.classes[int(idx)]
        candidates.append(
            Candidate(latex=c.latex, name=c.name, unicode=c.unicode, probability=round(float(probs[idx]), 6))
        )
    best = candidates[0]
    return PredictResponse(
        latex=best.latex,
        docs_latex=f"$$ {best.latex} $$",
        candidates=candidates,
        model_version=classifier.version,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        input_preview=preview_png(x),
    )


@router.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def create_app(settings: Settings | None = None, classifier: SymbolClassifier | None = None) -> FastAPI:
    """App factory. The classifier is loaded at startup unless one is injected (tests)."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        app.state.classifier = classifier or SymbolClassifier(settings.model_path, settings.labels_path)
        log.info("model %s loaded (%d classes)", app.state.classifier.version, len(app.state.classifier.classes))
        yield

    app = FastAPI(
        title="Handwritten Math → LaTeX",
        description="Draw or upload a discrete-math / set-theory symbol, get copy-ready LaTeX.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the offending input back, which
        # crashes on NaN (not JSON-encodable) and would echo multi-MB images.
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
