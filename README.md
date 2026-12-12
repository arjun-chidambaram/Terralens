# TerraLens

Offline semantic retrieval and multi-temporal change analysis workbench for satellite imagery (CPU-only, local SQLite + local files, zero runtime internet calls).

> [!NOTE]
> All bundled imagery, metadata, and evaluation benchmarks belong to the **Synthetic demo archive** (`data/scenes/`, `1024x1024 px` @ `6.0 m/px`, `EPSG:32643`, `8` acquisitions, `200` tiles).

---

## Architecture

```mermaid
flowchart LR
    Scenes["GeoTIFF Scenes (data/scenes)"] --> Ingest["Ingest & Tiler (256px, 32px overlap)"]
    Ingest --> Thumbnails["RGB Thumbnails (data/thumbnails)"]
    Ingest --> Embedder["Embedder (Tier A RemoteCLIP -> Tier B OpenCLIP -> Tier C 64d)"]
    Embedder --> Index["Vector Index (FAISS HNSW / NumPy fallback)"]
    Ingest --> SQLite["SQLite Store (scenes, tiles, candidates, append-only audit_log)"]
    Index --> Retrieval["Retrieval & Discovery API (/search, /discovery)"]
    Scenes --> Change["Multi-Temporal Change Engine (/change)"]
    Change --> SQLite
    Retrieval --> API["FastAPI Backend (backend/main.py)"]
    Change --> API
    SQLite --> API
    API --> UI["Offline React + Vite UI (frontend/dist, self-hosted fonts & CRS.Simple Leaflet)"]
```

---

## Setup on Windows (Python 3.12 + `.venv` + `scripts/tasks.py`)

GNU `make` is not required on Windows. All lifecycle commands run through `scripts/tasks.py` (with equivalent targets in `Makefile` for Linux/macOS):

```powershell
# 1. Create .venv, install pinned Python deps, and install frontend deps
python scripts/tasks.py setup

# 2. Build the production frontend bundle into frontend/dist/
.\.venv\Scripts\python.exe scripts/tasks.py build-ui

# (Optional) Build the static read-only preview into frontend/dist-preview/
.\.venv\Scripts\python.exe scripts/tasks.py build-preview

# 3. Run the FastAPI server (serves API + built frontend/dist/)
.\.venv\Scripts\python.exe scripts/tasks.py run --skip-build

# 4. Run the full pytest test suite
.\.venv\Scripts\python.exe scripts/tasks.py test

# 5. Run the offline evaluation suite (writes reports/evaluation.md and reports/evaluation.json)
.\.venv\Scripts\python.exe scripts/tasks.py eval
```

---

## Offline Packaging (`wheels/`, `models/`, `frontend/dist/`)

To air-gap TerraLens onto an offline Windows/Linux host:

1. **Python `wheels/` folder** (on a build machine with internet):
   ```powershell
   .\.venv\Scripts\python.exe -m pip download -r requirements.txt -d wheels
   ```
   Install offline on the target host:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r requirements.txt
   ```
2. **UI bundle (`frontend/dist/`)**: Build once with `scripts/tasks.py build-ui` (embeds Inter & JetBrains Mono variable `.woff2` fonts via `@fontsource-variable` and local Leaflet assets, with zero CDN URLs or online basemaps) and copy `frontend/dist/` alongside `backend/`, `scripts/`, `data/`, and `models/`.
3. **Optional vision-language weights (`models/`)**: Copy local checkpoints into `./models/` (details below). Without external weights, Tier (c) handcrafted embeddings run with zero downloads.
4. **Verify air-gapped behavior**: Run the self-test (patches `socket` to block all non-loopback network connections and scans `frontend/dist/`):
   ```powershell
   .\.venv\Scripts\python.exe scripts/selftest.py
   ```

---

## Ingesting New Imagery

- **Full archive build / rebuild** (drops and rebuilds `tiles`, `scenes`, and vector index):
  ```powershell
  .\.venv\Scripts\python.exe scripts/ingest.py
  ```
- **Incremental ingestion without rebuilding the index** (`scripts/ingest_new.py` checks source `sha256`, skips already-ingested scenes, and appends new vectors into the existing index):
  ```powershell
  .\.venv\Scripts\python.exe scripts/ingest_new.py --scenes path\to\new_scene.tif
  ```
  Optional path overrides accepted by both CLIs: `--scenes-dir`, `--db`, `--thumbnails-dir`, `--index-dir`, `--models-dir`, `--reports-dir`.

---

## Model Weights (`RemoteCLIP` / `GeoRSCLIP` / `OpenCLIP`)

`backend/ingest/embedder.py` checks `./models/` in strict priority order at startup and never triggers network downloads:

| Tier | Identifier | Expected Checkpoint Pattern in `./models/` |
|---|---|---|
| Tier (a) | `tier_a_remoteclip` | `*remoteclip*.pt` or `*georsclip*.pt` (`ViT-B-32`, `RN50`, `ViT-B-16`, or `ViT-L-14` via `open_clip`) |
| Tier (b) | `tier_b_openclip` | Any other `.pt`, `.pth`, `.bin`, or `.safetensors` OpenCLIP checkpoint |
| Tier (c) | `tier_c_handcrafted` | Built-in deterministic 64-dim spectral/NDVI/NDWI/texture/concept embedder |

See [models/MODELS.md](models/MODELS.md) for registry details.

**What changes when RemoteCLIP / GeoRSCLIP weights (plus `torch` CPU and `open_clip_torch`) are placed in `./models/`:**
1. Startup switches automatically from `tier_c_handcrafted` (`64`-dim keyword/concept fallback) to true vision-language CLIP embeddings for free-text queries, image-to-tile queries, clustering, and change evidence embeddings.
2. Free-text search generalizes beyond the Tier (c) keyword concept vocabulary.
3. Because `VectorIndex` persists the embedder tier/dimension in `index_meta.json` and refuses to mix embeddings from different tiers, you **must** rebuild the index once via `scripts/ingest.py` after adding weights.

---

## Running Evaluation

```powershell
.\.venv\Scripts\python.exe scripts/tasks.py eval
```

Outputs [reports/evaluation.md](reports/evaluation.md) and [reports/evaluation.json](reports/evaluation.json) with retrieval Recall@K / nDCG@10 (`6` queries), `TEST`-split region-level change metrics using the fixed `VAL`-calibrated threshold (`0.42`), single-toggle ablation across `TEST` and `ALL` scopes, p50/p95 query latencies (`n=54` text + `n=54` image queries), change analysis timings, storage footprint, and machine specs.

---

## Licences

| Component | Package | Licence |
|---|---|---|
| Backend Web Framework | `fastapi`, `pydantic`, `pytest`, `faiss-cpu` | `MIT` |
| ASGI Server / HTTP Client | `uvicorn`, `httpx` | `BSD-3-Clause` |
| Multipart Uploads | `python-multipart` | `Apache-2.0` |
| Geospatial & Numerics | `rasterio`, `scikit-learn`, `psutil` | `BSD-3-Clause` |
| Array / Scientific Stack | `numpy`, `scipy`, `scikit-image` | `BSD-3-Clause` (NumPy includes bundled `0BSD`/`MIT`/`Zlib`/`CC0-1.0` notices) |
| Imaging | `pillow` | `MIT-CMU` |
| Frontend UI & Charts | `react`, `react-dom`, `react-router-dom`, `recharts`, `framer-motion`, `tailwindcss`, `vite` | `MIT` |
| Map Viewer | `leaflet` | `BSD-2-Clause` |
| Icons | `lucide-react` | `ISC` |
| Self-Hosted Fonts | `@fontsource-variable/inter`, `@fontsource-variable/jetbrains-mono` | `OFL-1.1` |

---

## HONEST LIMITATIONS

Measured directly from [reports/evaluation.md](reports/evaluation.md) and [reports/evaluation.json](reports/evaluation.json):

- **Synthetic dataset only:** All `8` scenes and `200` tiles come from the offline **Synthetic demo archive** (`37.7487 km²` footprint, `301.9896 km²` multi-temporal). No real commercial or public satellite imagery was evaluated.
- **Indicative change numbers (not an independent test set):** Detector rules and thresholds were developed alongside this synthetic archive, and the `TEST` split is tiny (`2` persistent positive changes, `1` late-change case, and `4` no-change confounder cases), so one prediction shifts percentages sharply.
- **VAL calibration precision below target:** Calibration on the `VAL` split yielded `0.50` precision (`2/4` because negative case `nc_002` physically overlaps real change cells `r0c3`/`r1c3`), short of the `0.90` target precision, so the `0.42` VAL fallback threshold was retained.
- **Tier (c) handcrafted embedder fallback:** No RemoteCLIP/GeoRSCLIP/OpenCLIP weights are bundled in `./models/`, so retrieval ran on `tier_c_handcrafted` (`64d`) with keyword-to-concept mapping (`nDCG@10 = 0.9112`, `Recall@10 = 0.2145`, `p50 = 9.77 ms` text / `46.64 ms` image). Arbitrary out-of-vocabulary phrases hash deterministically rather than understanding unseen semantics.
- **Ablation steps with no measured effect on this archive:** Disabling radiometric `normalisation` or `seasonal` suppression produced `0` change across both `TEST` (`Precision 1.0000`, `Recall 1.0000`, `0` leaked) and `ALL` (`Precision 1.0000 (8/8)`, `Recall 1.0000 (8/8)`, `0/11` leaked) in the evaluation ablation table (whereas disabling `co-registration` drops `ALL` Recall to `0.7500 (6/8)`, disabling `quality masks` leaks `1/11`, and disabling `persistence` leaks `2/5` in `TEST` / `3/11` in `ALL`).
- **UMAP not installed -> PCA fallback:** `umap-learn` is omitted (to avoid heavy JIT build/runtime dependencies on Windows Python 3.12), so the Discovery scatter falls back to `scikit-learn` `PCA` for 2D coordinates alongside `HDBSCAN` clustering.

---

## DEMO SCRIPT (~3 Minutes)

Start the server (`.\.venv\Scripts\python.exe scripts/tasks.py run --skip-build`) and click **Demo mode** in the top bar (or walk manually):

1. **Problem framing (0:20):** Explain TerraLens's offline air-gapped mission — semantic search, precision-first multi-temporal change screening, human verification, and tamper-evident audit trails without cloud calls. Observe the honest **OFFLINE** badge in the top bar.
2. **Semantic Search (0:45):** Run `"newly built structures near a river"` and `"large vehicle concentrations on open ground"`. Note sub-`20 ms` local latency, CRS.Simple tile footprint highlights, and **Synthetic demo archive** labelling.
3. **Change Explorer (0:50):** Inspect a confirmed persistent change (`r2c1`) with its `"first seen 2023-10-15, last clear before 2023-04-15"` bracket (masked earlier under cloud). Toggle **Show suppressed false alarms** to show an **Auto-suppressed** cloud/seasonal confounder and the late single-scene change suppressed as `"not enough later observations"`.
4. **Review Queue (0:30):** Confirm one candidate (`A` key or **Confirm** button) and watch Rocchio feedback re-rank remaining candidates.
5. **Audit & Provenance (0:20):** Show the hash-chained **Audit & Provenance** entry (`Each entry is chained to the one before it`). Export GeoJSON/CSV if needed.
6. **Evaluation & Cleanup (0:25):** Show the `TEST`-split precision/recall and ablation chart driven live from `reports/evaluation.json`, then click **Reset demo decisions** (writes an audited `undo` entry without deleting audit rows).

---

## Online preview (Vercel)

> [!IMPORTANT]
> The deployed Vercel preview is **optional**, static, and strictly read-only. It is **never part of the offline TerraLens product** and contains no backend, database, cloud storage, or serverless functions. TerraLens itself runs 100% locally and offline on the analyst's own machine.

- **Snapshot data:** Precomputed results and downscaled WebP media live in [frontend/public/preview-data/](frontend/public/preview-data/) (`2.79 MB` total, exported from local SQLite + [reports/evaluation.json](reports/evaluation.json)).
- **Vercel project settings** (matching [frontend/vercel.json](frontend/vercel.json)):
  - **Root Directory:** `frontend`
  - **Framework Preset:** `Vite`
  - **Build Command:** `npm run build:preview` (runs `tsc -b && vite build --mode preview`, equivalent to `.\.venv\Scripts\python.exe scripts/tasks.py build-preview`)
  - **Output Directory:** `dist-preview`
- **SPA rewrites:** Handled by [frontend/vercel.json](frontend/vercel.json) so deep links such as `/change-explorer` resolve cleanly to `index.html`.
- **Refreshing the snapshot:** Run offline evaluation and export locally, then commit and push `frontend/public/preview-data/`:
  ```powershell
  .\.venv\Scripts\python.exe scripts/tasks.py eval
  .\.venv\Scripts\python.exe scripts/export_preview.py
  ```

---

## Live hosted demo (Render)

> [!IMPORTANT]
> The Render deployment (`Dockerfile` + `render.yaml`) is an optional demo copy of the real full-stack app. The real TerraLens product runs locally and fully offline.

- **Multi-stage Docker image ([Dockerfile](Dockerfile)):**
  - **Stage 1 (`node:22-alpine`):** runs `npm ci && npm run build` (the normal offline build into `frontend/dist`, never `build:preview`).
  - **Stage 2 (`python:3.12-slim`):** installs `requirements.txt` (with automatic NumPy cosine fallback if `faiss-cpu` fails; no `torch` or `open_clip`), generates the `Synthetic demo archive`, SQLite DB, thumbnails, vector index, initial change candidates, and `reports/evaluation.json` at image build time, and starts single-worker `uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`.
- **Blueprint ([render.yaml](render.yaml)) & ignore rules ([.dockerignore](.dockerignore)):** Configures a Docker web service with `healthCheckPath: /health`, `TERRALENS_HOSTED_DEMO=1` (shows the banner `"Hosted demo on a Synthetic demo archive. The real TerraLens runs fully offline."` while `/system/info` reports real network status `ONLINE`), and single-thread BLAS/OMP variables (`OMP_NUM_THREADS=1`, etc.) to limit runtime memory.
