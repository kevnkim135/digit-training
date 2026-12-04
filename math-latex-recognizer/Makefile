# Common tasks (Linux / macOS). Run from math-latex-recognizer/.
VENV   ?= ../.venv
PY     := $(VENV)/bin/python
PYTHON ?= python3.11

.PHONY: venv install install-train test lint serve train train-mlp evaluate extension-zip

venv:
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)

install: venv
	$(PY) -m pip install -r requirements-dev.txt

install-train: venv
	$(PY) -m pip install -r requirements-train.txt -r requirements-dev.txt

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check .

serve:
	$(VENV)/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

train:
	$(PY) -m training.train_cnn

train-mlp:
	$(PY) -m training.train_mlp

evaluate:
	$(PY) -m training.evaluate

extension-zip:
	cd extension && zip -r ../math-latex-extension.zip . -x '.*'
