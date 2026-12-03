# CLAUDE.md — Handwritten Digit & Math-to-LaTeX Recognition Engine

## Project Overview
This is a two-stage supervised deep learning and computer vision project:
1. **Stage 1 — From-Scratch MLP (MNIST):** A pure-Python multi-layer perceptron built without high-level ML frameworks (no TensorFlow/PyTorch) to classify handwritten digits. Includes raw MNIST IDX binary parsing, forward propagation, loss computation, manual backpropagation, parameter updates, and weight persistence.
2. **Stage 2 — Math-to-LaTeX CNN & Web Utility (HASYv2):** A Convolutional Neural Network (CNN) built with TensorFlow/Keras trained on a curated 57-class discrete-math / set-theory subset of HASYv2, served by a local FastAPI backend to a web drawing page and a **Chrome extension** that output copy-ready Auto-LaTeX (`$$ ... $$`) for Google Docs. The end goal is the extension: draw, paste or right-click an image of a symbol → LaTeX on the clipboard.

## Tech Stack
- **Language:** Python 3.11 for Stage 2 (TensorFlow does not support 3.14+); Stage 1 runs on any Python 3
- **Stage 1 (MLP):** Pure Python (keep framework-free—do not introduce Keras/PyTorch here)
- **Stage 2 (CNN):** TensorFlow/Keras for training, exported to TFLite; served with `ai-edge-litert`; Pillow + NumPy for preprocessing
- **Backend:** FastAPI + uvicorn (local, `127.0.0.1:8000`), vanilla HTML/CSS/JS canvas page
- **Extension:** Chrome Manifest V3, plain JS, calls the local backend
- **Tooling:** pytest, ruff, GitHub Actions (CI + extension packaging/release), systemd user unit for Linux

## Repository Structure
```text
.
├── mnist/                       # Stage 1 (run its commands from inside mnist/)
│   ├── src/                     # pure-Python MNIST MLP, IDX loader, draw pad, evaluate_mnist.py
│   ├── data/                    # MNIST IDX files (tracked)
│   └── weights.json             # trained weights
├── .github/workflows/ci-cd.yml  # CI (lint, tests, Stage 1 regression) + CD (extension zip / release)
└── math-latex-recognizer/       # Stage 2
    ├── latex_recognizer/        # symbols.py (classes→LaTeX), preprocessing.py (shared train/serve), dataset.py, mlp.py
    ├── training/                # train_cnn.py, train_mlp.py, evaluate.py
    ├── models/                  # hasy_cnn.tflite, labels.json, metrics.json, mlp_metrics.json, curves
    ├── app/                     # FastAPI backend + static web page
    ├── extension/               # Chrome extension
    ├── systemd/                 # Linux user service for the backend
    ├── tests/                   # pytest suite
    ├── data/                    # HASYv2 (gitignored)
    └── src/, math_weights.json, vocab.json   # legacy Stage 2 MLP scripts (superseded; see below)
```

## Current Status & Remaining Tasks

### Completed
- [x] Pure-Python MLP architecture and MNIST IDX binary file parsing
- [x] Forward pass, manual backpropagation, and weight saving/loading
- [x] HASYv2 preprocessing & class mapping: 57 curated classes (near-duplicates merged), one `fit_to_frame` function shared by training and serving, `models/labels.json`
- [x] Fixed the HASYv2 split bug (first-20k-rows positional split left 37 classes test-only) → stratified 80/10/10
- [x] CNN trained & evaluated: **97.47% test / 97.31% val, 57 classes** (top-3 99.14%); MNIST MLP: **96.34%** on 10k test
- [x] Exported `.keras` + `.tflite` (TFLite verified 100% top-1 agreement with Keras)
- [x] Web utility: canvas with undo/clear, image upload, top-5, copy `$$ ... $$`
- [x] Chrome extension: draw / paste screenshot / right-click image → auto-copied LaTeX
- [x] README, tests (91), CI/CD

### Possible next steps
- [ ] Multi-symbol expressions (segmentation + digit/letter classes)
- [ ] In-browser inference (TF.js / LiteRT web) so the extension needs no local backend
- [ ] Writer-independent evaluation split
- [ ] Delete legacy `math-latex-recognizer/src/`, `math_weights.json`, `vocab.json` once the user confirms

## Guidelines for Claude Code
1. **Keep Stage 1 Pure:** Never refactor the MNIST MLP to use TensorFlow, Keras, or PyTorch. Its core value is being a first-principles implementation.
2. **Match Preprocessing Exactly:** Any image coming from the web canvas, extension or uploads must go through `latex_recognizer/preprocessing.py` — the same code used to build the training set. Changing it requires checking that HASYv2 images still preprocess identically (or retraining).
3. **Log Metrics Clearly:** When writing or updating training/evaluation scripts, always print and save final test accuracy, validation accuracy, and total number of classes so they are easy to reference.
4. **Keep the Web App Lightweight:** Avoid over-engineering with heavy databases, Docker, or cloud infrastructure unless explicitly requested. A local Python backend + simple frontend is preferred.
5. **Reordering `SYMBOLS` requires retraining** — the class index is the list position (a test guards `labels.json` against drift).

## Common Commands
Run from `math-latex-recognizer/` unless noted (venv at repo root: `../.venv`, Python 3.11):
- **Install:** `make install` (serving + tests) / `make install-train` (adds TensorFlow)
- **Run MNIST MLP training (from `mnist/`):** `python3 src/main.py`; evaluate: `python3 src/evaluate_mnist.py`
- **Run HASYv2 CNN training:** `make train` (`python -m training.train_cnn`); baseline MLP: `make train-mlp`
- **Start backend + web page:** `make serve` (`uvicorn app.main:app --host 127.0.0.1 --port 8000`)
- **Tests / lint:** `make test lint`
- **Extension:** `chrome://extensions` → Developer mode → Load unpacked → `math-latex-recognizer/extension/`
