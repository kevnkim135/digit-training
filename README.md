# Handwritten Digit & Math-to-LaTeX Recognition

Two-stage computer-vision project, ending in a **Chrome extension that turns an image or drawing of a math symbol into copy-ready LaTeX** for Google Docs.

1. **Stage 1: from-scratch MLP (MNIST).** A pure-Python multi-layer perceptron with no ML framework: raw IDX parsing, forward pass, manual backpropagation, mini-batch SGD and weight persistence.
2. **Stage 2: math-symbol CNN (HASYv2).** A Keras CNN trained on 57 discrete-math and set-theory symbols. The Chrome extension runs the model **entirely in the browser**, with no server, no network calls and no install beyond loading the extension. A small FastAPI backend serves the same model as a web demo and JSON API.

## Results

| Model | Task | Test accuracy |
|---|---|---|
| Stage 1 MLP, pure Python (784-128-128-10) | MNIST digits, full 10k test set | **96.34%** |
| Stage 2 MLP baseline, pure Python (1024-256-128-57) | 57 HASYv2 symbols | **93.35%** |
| Stage 2 CNN, Keras → TFLite (679k params) | 57 HASYv2 symbols | **97.91%** (top-3 99.27%, top-5 99.56%) |

The CNN reaches **97.59%** validation accuracy. Both Stage 2 models use the same stratified 80/10/10 split (45,815 / 5,729 / 5,729 images, seed 42). Full metrics, including per-class accuracy and the most common confusions, are in [`models/metrics.json`](math-latex-recognizer/models/metrics.json) and [`models/mlp_metrics.json`](math-latex-recognizer/models/mlp_metrics.json). Training curves are in [`models/training_curves.png`](math-latex-recognizer/models/training_curves.png).

The most common CNN mistakes are look-alikes: `\forall` → `\vee`, `\in` → `\subset`, `\lfloor` → `\mid`.

## How it works

```
 Chrome extension (everything runs locally in the browser)
  • draw on canvas    ─┐   lib/preprocess.js          lib/cnn.js
  • paste screenshot  ─┼─▶ 32×32 binary image  ──▶   CNN (model/weights.bin) ──▶ top-5 symbols
  • right-click image ─┘   (bit-identical port          (BN folded into conv,
                            of preprocessing.py)          matches TFLite < 1e-4)
                                                                     │
        "$$ \subseteq $$" copied to clipboard → paste into Google Docs ◀┘

 Web demo / API:  FastAPI (127.0.0.1:8000) → preprocessing.py → TFLite CNN
```

**Preprocessing parity.** Every image the model sees goes through one function, `fit_to_frame` in [`latex_recognizer/preprocessing.py`](math-latex-recognizer/latex_recognizer/preprocessing.py). That covers training images, canvas drawings and uploaded screenshots. It crops to the ink, scales the longer side to 32 px, centers the result and binarizes it, which is exactly how HASYv2 images are framed. Canvas strokes are rasterized at HASYv2's measured 2 px stroke width. Large screenshots are shrunk with an "any ink" rule so thin pen lines don't disappear.

The extension's [`lib/preprocess.js`](math-latex-recognizer/extension/lib/preprocess.js) is a line-for-line port. Both versions use only integer or exactly-rounded arithmetic: exact area resampling, Pillow's integer luma formula, and capsule-shaped stroke rasterization. A test runs both on about 300 drawings and images and requires **bit-identical** 32×32 outputs. The models were retrained on this exact preprocessing.

**In-browser inference.** [`training/export_web_model.py`](math-latex-recognizer/training/export_web_model.py) folds each batch-norm layer into the convolution before it and writes `extension/model/model.json` plus a 2.7 MB `weights.bin` (float32). [`lib/cnn.js`](math-latex-recognizer/extension/lib/cnn.js) is a dependency-free engine for conv, max-pool and dense layers. It takes about 15 ms per symbol and its probabilities match the TFLite model to within 1e-4.

**Curated classes.** HASYv2 has 369 classes, many of which can't be told apart from a drawing alone. The 57 classes here merge such near-duplicates, for example `\varnothing`/`\O` → `\emptyset`, `|` → `\mid`, `\mathds{R}` → `\mathbb{R}` and `\vDash` → `\models`. The mapping lives in [`latex_recognizer/symbols.py`](math-latex-recognizer/latex_recognizer/symbols.py).

Supported symbols: ∈ `\in` ∉ `\notin` ∋ `\ni` ⊂ `\subset` ⊆ `\subseteq` ⊃ `\supset` ⊇ `\supseteq` ⊈ `\nsubseteq` ∪ `\cup` ∩ `\cap` ∅ `\emptyset` ∖ `\setminus` × `\times` 𝒫 `\mathcal{P}` ℵ `\aleph` { `\{` } `\}` ℕ `\mathbb{N}` ℤ `\mathbb{Z}` ℚ `\mathbb{Q}` ℝ `\mathbb{R}` ℂ `\mathbb{C}` ∀ `\forall` ∃ `\exists` ∄ `\nexists` ¬ `\neg` ∧ `\wedge` ∨ `\vee` ⊕ `\oplus` ⇒ `\Rightarrow` ⇔ `\Leftrightarrow` → `\rightarrow` ↔ `\leftrightarrow` ↦ `\mapsto` ⊤ `\top` ⊥ `\bot` ⊢ `\vdash` ⊨ `\models` ∴ `\therefore` ∵ `\because` ≤ `\leq` ≥ `\geq` < `<` > `>` ≠ `\neq` ≡ `\equiv` ∼ `\sim` ∣ `\mid` ∤ `\nmid` ∘ `\circ` ∑ `\sum` ∏ `\prod` ∞ `\infty` ⌊ `\lfloor` ⌋ `\rfloor` ⌈ `\lceil` ⌉ `\rceil`

## Quick start

### Install the Chrome extension

No Python, server or dataset is needed. The trained model ships inside the extension.

1. Get the extension folder: clone this repo, or download `math-latex-extension.zip` from a [GitHub Release](../../releases) or the CI run's artifacts and unzip it.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Click **Load unpacked** and select `math-latex-recognizer/extension/` (or the unzipped folder).

Then use it in any of three ways:

- **Draw:** click the toolbar icon (or press Alt+Shift+L) and draw the symbol.
- **Paste:** take a screenshot of a symbol, open the popup, switch to **Image** and press ⌘V / Ctrl+V. You can also drop or choose a file.
- **Right-click an image** on any web page and choose **Convert image to LaTeX**. The first time you do this on a site, Chrome asks for permission to read images from it.

**Press Enter** in the popup to put the result straight into the Google Doc at your cursor (or into whatever text field is focused) and clear the pad for the next symbol. The result, for example `$$ \subseteq $$`, is also copied to your clipboard automatically. Paste it into Google Docs with automatic LaTeX conversion turned on. Click another candidate to copy that one instead.

To build an expression from several symbols, untick **Wrap in $$ … $$** in the popup. Each symbol is then copied as bare LaTeX followed by a space, for example `\forall `. Paste the pieces one after another, then put `$$` around the whole line yourself. Google Docs turns `$$ … $$` into a centered equation; to keep the raw text instead, turn off **Tools → Preferences → Automatically detect LaTeX**.

### Web demo and API (optional)

Requires Python 3.11 (TensorFlow, used only for training, does not support 3.14+). The trained model is committed, so you don't need the dataset.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r math-latex-recognizer/requirements-dev.txt

cd math-latex-recognizer
../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> for the web drawing page, or <http://127.0.0.1:8000/docs> for the API docs.

**Limitations.** The extension recognizes **one symbol per image**: crop screenshots tightly around a single symbol. Whole expressions would need symbol segmentation plus digit and letter classes, which aren't implemented yet. Nothing leaves your machine: images are processed in the extension itself, and right-clicked images are fetched only after you grant permission for that site.

## Training (Stage 2)

Download [HASYv2](https://zenodo.org/records/259444) and extract `HASYv2.tar.bz2` into `math-latex-recognizer/data/`, so that it contains `hasy-data/` and `hasy-data-labels.csv`. The dataset is gitignored.

```bash
cd math-latex-recognizer
../.venv/bin/pip install -r requirements-train.txt
../.venv/bin/python -m training.train_cnn     # ~11 min on an Apple-silicon CPU; writes models/
../.venv/bin/python -m training.train_mlp     # pure-Python baseline, ~30 min
../.venv/bin/python -m training.evaluate      # re-check the served TFLite file on the test split
```

`train_cnn` exports the Keras model and converts it to TFLite. It checks that the TFLite model agrees with Keras on 100% of the test set, then writes `labels.json` and `metrics.json`. Finally it exports the in-browser model to `extension/model/`, checking that the folded weights reproduce Keras's outputs to within 1e-4. To re-export the browser model on its own, run `python -m training.export_web_model`.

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

There are 93 tests. They cover the preprocessing rules and its equivalence with HASYv2 framing; **JavaScript-vs-Python parity**, run through Node, for preprocessing (bit-identical) and for the CNN (matches TFLite); a numerical gradient check of the from-scratch backprop, the API including malformed input, and end-to-end recognition of drawn strokes and of large, thin-stroke and inverted images with the real model.

GitHub Actions ([`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml)) runs on Ubuntu:

- **CI** (every push and PR): `ruff`, the full test suite (including the Node parity tests), and a Stage 1 regression check that `weights.json` still scores at least 96% on MNIST.
- **CD**: syntax-checks the extension and builds the extension zip as a workflow artifact on every push to `main`. Pushing a tag like `v1.0.0` (it must match `manifest.json`'s version) publishes a GitHub Release with the zip attached.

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
    ├── training/                train_cnn.py, train_mlp.py, evaluate.py, export_web_model.py
    ├── models/                  hasy_cnn.tflite, labels.json, metrics, curves
    ├── app/                     FastAPI web demo + JSON API (app/static)
    ├── extension/               Chrome extension (Manifest V3)
    │   ├── lib/                 preprocess.js + cnn.js (in-browser preprocessing and inference)
    │   └── model/               model.json + weights.bin (exported CNN)
    └── tests/                   pytest suite + tests/js Node parity harness
```

## Design notes

- **Kept lightweight on purpose.** There's no database, cache, containers or cloud, as the project guidelines prefer. The extension needs no server at all, and the demo backend is a single local FastAPI process. Inference takes milliseconds, so there's nothing for a cache to speed up.
- **Why a hand-written JS engine instead of TF.js?** After folding, the network is just conv, max-pool and dense layers (679k parameters). A roughly 150-line engine avoids a multi-megabyte runtime dependency and keeps the extension within Manifest V3's no-remote-code rules. It's also easy to test for exact parity with TFLite.
- **Fixed data split.** The original HASYv2 loader took the first 20k CSV rows and split them 80/20 by position. Because the CSV is grouped by symbol, 37 classes appeared only in the test set. The stratified split puts every class in train, validation and test at the same ratio.
- **The split is writer-dependent.** The same person's handwriting can appear in both train and test, so accuracy on a brand-new writer will likely be somewhat lower than these numbers.
