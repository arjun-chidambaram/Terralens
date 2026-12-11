.PHONY: setup run test eval build-ui

ifeq ($(OS),Windows_NT)
	VENV_BIN := .venv/Scripts
	PYTHON_SYS := python
	NPM := npm.cmd
else
	VENV_BIN := .venv/bin
	PYTHON_SYS := python3.11
	NPM := npm
endif

VENV_PYTHON := $(VENV_BIN)/python
VENV_PIP := $(VENV_BIN)/pip

setup:
	@if [ ! -d ".venv" ]; then $(PYTHON_SYS) -m venv .venv; fi
	$(VENV_PIP) install -r requirements.txt
	cd frontend && $(NPM) install

build-ui:
	cd frontend && $(NPM) run build

run: build-ui
	$(VENV_PYTHON) -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

test:
	$(VENV_PYTHON) -m pytest -v

eval:
	$(VENV_PYTHON) scripts/eval.py
