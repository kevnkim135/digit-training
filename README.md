# Handwritten Digit & Math-to-LaTeX Recognition

Two-stage computer-vision project, ending in a **Chrome extension that turns an image or drawing of a math symbol into copy-ready LaTeX** for Google Docs.

1. **Stage 1: from-scratch MLP (MNIST).** A pure-Python multi-layer perceptron with no ML framework: raw IDX parsing, forward pass, manual backpropagation, mini-batch SGD and weight persistence.
2. **Stage 2: math-symbol CNN (HASYv2).** A Keras CNN trained on 57 discrete-math and set-theory symbols. It's served by a local FastAPI backend that powers both a web drawing page and the Chrome extension.

## Results

| Model | Task | Test accuracy |
|---|---|---|
| Stage 1 MLP, pure Python (784-128-128-10) | MNIST digits, full 10k test set | **96.34%** |
| Stage 2 MLP baseline, pure Python (1024-256-128-57) | 57 HASYv2 symbols | **93.47%** |
| Stage 2 CNN, Keras → TFLite (679k params) | 57 HASYv2 symbols | **97.47%** (top-3 99.14%, top-5 99.48%) |

Both Stage 2 models use the same stratified 80/10/10 split (45,815 / 5,729 / 5,729 images, seed 42). Full metrics, including per-class accuracy and the most common confusions, are in [`models/metrics.json`](math-latex-recognizer/models/metrics.json) and [`models/mlp_metrics.json`](math-latex-recognizer/models/mlp_metrics.json). Training curves are in [`models/training_curves.png`](math-latex-recognizer/models/training_curves.png).

The most common CNN mistakes are look-alikes: `\in` → `\subset`, `\forall` → `\vee`, `\lfloor` → `\mid`.

## How it works

```
 Chrome extension ──┐                      FastAPI backend (127.0.0.1:8000)
  • draw on canvas  │  strokes / image     ┌──────────────────────────────────────┐
  • paste screenshot├────────────────────▶│ preprocessing (shared with training) │
  • right-click img │   JSON over HTTP     │   → 32×32 binary image               │
 Web page (/) ──────┘                      │ TFLite CNN → top-5 symbols           │
        ▲                                  └──────────────────────────────────────┘
        └──── "$$ \subseteq $$" copied to clipboard → paste into Google Docs
```

**Preprocessing parity.** Every image the model sees goes through one function, `fit_to_frame` in [`latex_recognizer/preprocessing.py`](math-latex-recognizer/latex_recognizer/preprocessing.py). That covers training images, canvas drawings and uploaded screenshots. It crops to the ink, scales the longer side to 32 px, centers the result and binarizes it, which is exactly how HASYv2 images are framed. Canvas strokes are rasterized at HASYv2's measured 2 px stroke width. Large screenshots are shrunk with an "any ink" rule so thin pen lines don't disappear.

**Curated classes.** HASYv2 has 369 classes, many of which can't be told apart from a drawing alone. The 57 classes here merge such near-duplicates, for example `\varnothing`/`\O` → `\emptyset`, `|` → `\mid`, `\mathds{R}` → `\mathbb{R}` and `\vDash` → `\models`. The mapping lives in [`latex_recognizer/symbols.py`](math-latex-recognizer/latex_recognizer/symbols.py).

Supported symbols: ∈ `\in` ∉ `\notin` ∋ `\ni` ⊂ `\subset` ⊆ `\subseteq` ⊃ `\supset` ⊇ `\supseteq` ⊈ `\nsubseteq` ∪ `\cup` ∩ `\cap` ∅ `\emptyset` ∖ `\setminus` × `\times` 𝒫 `\mathcal{P}` ℵ `\aleph` { `\{` } `\}` ℕ `\mathbb{N}` ℤ `\mathbb{Z}` ℚ `\mathbb{Q}` ℝ `\mathbb{R}` ℂ `\mathbb{C}` ∀ `\forall` ∃ `\exists` ∄ `\nexists` ¬ `\neg` ∧ `\wedge` ∨ `\vee` ⊕ `\oplus` ⇒ `\Rightarrow` ⇔ `\Leftrightarrow` → `\rightarrow` ↔ `\leftrightarrow` ↦ `\mapsto` ⊤ `\top` ⊥ `\bot` ⊢ `\vdash` ⊨ `\models` ∴ `\therefore` ∵ `\because` ≤ `\leq` ≥ `\geq` < `<` > `>` ≠ `\neq` ≡ `\equiv` ∼ `\sim` ∣ `\mid` ∤ `\nmid` ∘ `\circ` ∑ `\sum` ∏ `\prod` ∞ `\infty` ⌊ `\lfloor` ⌋ `\rfloor` ⌈ `\lceil` ⌉ `\rceil`

## Quick start

Requires Python 3.11 (TensorFlow, used only for training, does not support 3.14+). The trained model is committed, so you don't need the dataset to run the app.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r math-latex-recognizer/requirements-dev.txt

cd math-latex-recognizer
../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> for the web drawing page, or <http://127.0.0.1:8000/docs> for the API docs.

### Install the Chrome extension

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and select `math-latex-recognizer/extension/`.
3. Keep the backend running (see above, or [start it automatically on Linux](#run-the-backend-at-login-linux)).

Then use it in any of three ways:

- **Draw:** click the toolbar icon (or press Alt+Shift+L) and draw the symbol.
- **Paste:** take a screenshot of a symbol, open the popup, switch to **Image** and press ⌘V / Ctrl+V. You can also drop or choose a file.
- **Right-click an image** on any web page and choose **Convert image to LaTeX**. The first time you do this on a site, Chrome asks for permission to read images from it.

The result, for example `$$ \subseteq $$`, is copied to your clipboard automatically. Paste it into Google Docs with automatic LaTeX conversion turned on. Click another candidate to copy that one instead.

**Limitations.** The extension recognizes **one symbol per image**: crop screenshots tightly around a single symbol. Whole expressions would need symbol segmentation plus digit and letter classes, which aren't implemented yet. The backend has to be running locally.

## Training (Stage 2)

Download [HASYv2](https://zenodo.org/records/259444) and extract `HASYv2.tar.bz2` into `math-latex-recognizer/data/`, so that it contains `hasy-data/` and `hasy-data-labels.csv`. The dataset is gitignored.

```bash
cd math-latex-recognizer
../.venv/bin/pip install -r requirements-train.txt
../.venv/bin/python -m training.train_cnn     # ~11 min on an Apple-silicon CPU; writes models/
../.venv/bin/python -m training.train_mlp     # pure-Python baseline, ~30 min
../.venv/bin/python -m training.evaluate      # re-check the served TFLite file on the test split
```

`train_cnn` exports the Keras model, converts it to TFLite and verifies that the TFLite model agrees with Keras on 100% of the test set before writing `labels.json` and `metrics.json`.

## Stage 1 (MNIST, pure Python)

```bash
cd mnist
python3 src/main.py              # train (writes weights.json)
python3 src/evaluate_mnist.py    # evaluate weights.json on the 10k test set
python3 src/draw_pad.py          # local digit drawing pad
```

## Tests and CI/CD

```bash
cd math-latex-recognizer && make test lint
```

There are 91 tests. They cover the preprocessing rules and its equivalence with HASYv2 framing, a numerical gradient check of the from-scratch backprop, the API including malformed input, and end-to-end recognition of drawn strokes and of large, thin-stroke and inverted images with the real model.

GitHub Actions ([`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml)) runs on Ubuntu:

- **CI** (every push and PR): `ruff`, the full test suite, and a Stage 1 regression check that `weights.json` still scores at least 96% on MNIST.
- **CD**: builds the extension zip as a workflow artifact on every push to `main`. Pushing a tag like `v1.0.0` (it must match `manifest.json`'s version) publishes a GitHub Release with the zip attached.

## Run the backend at login (Linux)

A systemd user service is included:

```bash
cd math-latex-recognizer
mkdir -p ~/.config/systemd/user
cp systemd/latex-recognizer.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now latex-recognizer
```

It assumes the repo is at `~/digit-training`. If it isn't, edit the two paths in the unit file.

## Repository layout

```text
.
├── mnist/                       Stage 1: hand-coded MNIST network
│   ├── src/                     pure-Python MLP, IDX loader, draw pad, evaluate_mnist.py
│   ├── data/                    MNIST IDX files
│   └── weights.json             trained weights
├── .github/workflows/ci-cd.yml  CI/CD pipeline
└── math-latex-recognizer/       Stage 2
    ├── latex_recognizer/        symbols, preprocessing, dataset/split, from-scratch MLP
    ├── training/                train_cnn.py, train_mlp.py, evaluate.py
    ├── models/                  hasy_cnn.tflite, labels.json, metrics, curves
    ├── app/                     FastAPI backend + web drawing page (app/static)
    ├── extension/               Chrome extension (Manifest V3)
    ├── systemd/                 Linux user service for the backend
    └── tests/
```

## Design notes

- **Kept lightweight on purpose.** The backend is a single local FastAPI process with no database, cache or containers, as the project guidelines prefer. Inference takes under 5 ms, so there's nothing for a cache to speed up.
- **Fixed data split.** The original HASYv2 loader took the first 20k CSV rows and split them 80/20 by position. Because the CSV is grouped by symbol, 37 classes appeared only in the test set. The stratified split puts every class in train, validation and test at the same ratio.
- **The split is writer-dependent.** The same person's handwriting can appear in both train and test, so accuracy on a brand-new writer will likely be somewhat lower than these numbers.
