# TerraLens

Offline system for semantic retrieval and multi-temporal change analysis of satellite imagery.

## Stack & Environment

- **Python:** 3.12 (CPU-only; verified on Python 3.12.10 on Windows)
- **Backend:** FastAPI, Uvicorn, SQLite (`scenes`, `tiles`, `change_candidates`, append-only `audit_log`), `rasterio`, `numpy`, `scikit-image`, `scikit-learn`, `faiss-cpu`
- **Frontend:** React + Vite + TypeScript + Tailwind CSS v4, Framer Motion, self-hosted `Inter` and `JetBrains Mono` fonts

## Architecture Principles

- **Zero runtime network usage:** No CDNs, Google Fonts, online map tiles, or external APIs. Self-hosted fonts (`Inter`, `JetBrains Mono`) and bundled icons only.
- **CPU-only execution:** Designed for local CPU environments (8 GB RAM budget) with graceful fallbacks when ML model weights are absent.
- **Honest telemetry & evaluation:** Startup performs one bounded 2s TCP check to report `OFFLINE` or `ONLINE` accurately. Metrics are only shown after computation by `scripts/eval.py`.
- **Append-only provenance:** SQLite `audit_log` enforces immutability via `BEFORE UPDATE` and `BEFORE DELETE` triggers.

## Directory Layout

- `backend/` — FastAPI service, SQLite schema, system telemetry, static UI serving
- `frontend/` — Vite + React + TypeScript + Tailwind CSS application shell
- `scripts/` — Cross-platform task runner (`tasks.py`) and evaluation runner (`eval.py`)
- `data/` — Local SQLite database and imagery archive
- `models/` — Local model weights
- `reports/` — Computed evaluation outputs
- `tests/` — Automated backend & integration tests

## Commands (Cross-Platform)

Use `scripts/tasks.py` on Windows (no GNU `make` required), Linux, or macOS:

```powershell
# Windows (using Python 3.12)
python scripts/tasks.py setup     # Create .venv, install requirements.txt and frontend npm dependencies
python scripts/tasks.py build-ui  # Build Vite frontend into frontend/dist
python scripts/tasks.py run       # Build UI and launch FastAPI on http://127.0.0.1:8000
python scripts/tasks.py test      # Run pytest suite
python scripts/tasks.py eval      # Run evaluation script
```

Optional flags for `run` and `test`:

```powershell
python scripts/tasks.py run --skip-build --port 8000
python scripts/tasks.py test -k network
```

On Linux/macOS with GNU `make` installed, `Makefile` delegates directly to `scripts/tasks.py`:

```bash
make setup
make build-ui
make run
make test
make eval
```
