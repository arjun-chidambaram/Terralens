# TerraLens

Offline system for semantic retrieval and multi-temporal change analysis of satellite imagery.

## Architecture Principles

- **Zero runtime network usage:** No CDNs, Google Fonts, online map tiles, or external APIs. Self-hosted fonts (`Inter`, `JetBrains Mono`) and bundled icons only.
- **CPU-only execution:** Designed for local CPU environments (8 GB RAM budget) with graceful fallbacks when ML model weights are absent.
- **Honest telemetry & evaluation:** Startup performs one bounded 2s TCP check to report `OFFLINE` or `ONLINE` accurately. Metrics are only shown after computation by `scripts/eval.py`.
- **Append-only provenance:** SQLite `audit_log` enforces immutability via `BEFORE UPDATE` and `BEFORE DELETE` triggers.

## Directory Layout

- `backend/` — FastAPI service, SQLite schema, system telemetry, static UI serving
- `frontend/` — Vite + React + TypeScript + Tailwind CSS application shell
- `scripts/` — CLI utilities and evaluation runner (`eval.py`)
- `data/` — Local SQLite database and imagery archive
- `models/` — Local model weights
- `reports/` — Computed evaluation outputs
- `tests/` — Automated backend & integration tests

## Commands

```bash
make setup     # Create .venv, install requirements.txt and frontend npm dependencies
make build-ui  # Build Vite frontend into frontend/dist
make run       # Build UI and launch FastAPI on http://127.0.0.1:8000
make test      # Run pytest suite
make eval      # Run evaluation script
```
