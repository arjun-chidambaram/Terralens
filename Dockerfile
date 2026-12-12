# Stage 1: Build the normal TerraLens React + Vite frontend (never build:preview)
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.12-slim backend serving API + built UI on 0.0.0.0:$PORT
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    TERRALENS_HOSTED_DEMO=1 \
    PORT=8000

WORKDIR /app

# System runtime libraries required by rasterio (libexpat1) and scikit-learn/faiss-cpu (libgomp1) on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned dependencies (no torch/open_clip; fallback to NumPy cosine if faiss-cpu fails)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    || (grep -v '^faiss-cpu' requirements.txt > /tmp/requirements-nofaiss.txt \
        && pip install --no-cache-dir -r /tmp/requirements-nofaiss.txt \
        && rm -f /tmp/requirements-nofaiss.txt)

# Copy backend, build/ingest scripts, calibrated threshold config, and compiled frontend
COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY README.md ./
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN echo "=== [Build 0/5] Verifying Python imports and required image files ===" \
    && python -c "from pathlib import Path; req = ['models/change_threshold.json', 'models/MODELS.md', 'backend/main.py', 'scripts/make_demo_data.py', 'scripts/ingest.py', 'scripts/evaluate.py', 'frontend/dist/index.html']; missing = [p for p in req if not Path(p).is_file()]; assert not missing, f'Missing required build files: {missing}'; import rasterio, skimage, scipy, numpy, sklearn, faiss, PIL; print('imports ok')"

# Build archive, DB, vector index, persisted candidates, evaluation benchmarks, and verify outputs
RUN mkdir -p data models reports

RUN echo "=== [Build 1/5] Generating synthetic demo archive ===" \
    && python scripts/make_demo_data.py --out data --seed 42

RUN echo "=== [Build 2/5] Ingesting scenes, thumbnails, and vector index ===" \
    && python scripts/ingest.py

RUN echo "=== [Build 3/5] Running baseline change analysis ===" \
    && python -c "from backend.change.config import ChangeAnalysisConfig; from backend.change.pipeline import run_change_analysis; from backend.config import CHANGE_MEDIA_DIR, CHANGE_THRESHOLD_PATH, MODELS_DIR, get_db_path; from backend.ingest.embedder import select_embedder; res = run_change_analysis(db_path=get_db_path(), media_dir=CHANGE_MEDIA_DIR, embedder=select_embedder(MODELS_DIR), config=ChangeAnalysisConfig.from_threshold_file(CHANGE_THRESHOLD_PATH), persist=True); print('Change analysis persisted:', res['reported_count'], 'reported,', res['suppressed_count'], 'suppressed')"

RUN echo "=== [Build 4/5] Computing evaluation benchmarks ===" \
    && python scripts/evaluate.py

RUN echo "=== [Build 5/5] Verifying built container artifacts ===" \
    && python -c "import json, sqlite3; from pathlib import Path; assert Path('data/terralens.db').is_file(), 'Missing SQLite DB'; assert Path('data/index/tiles.faiss').is_file() or Path('data/index/tiles_vectors.npz').is_file(), 'Missing vector index'; thumbs = list(Path('data/thumbnails').rglob('*.png')); assert len(thumbs) >= 200, f'Expected >=200 thumbnails, got {len(thumbs)}'; ev = json.loads(Path('reports/evaluation.json').read_text(encoding='utf-8')); assert 'retrieval' in ev and 'change_detection' in ev; conn = sqlite3.connect('data/terralens.db'); cnt = conn.execute('SELECT COUNT(*) FROM change_candidates').fetchone()[0]; conn.close(); assert cnt > 0, 'No change candidates persisted'; print(f'Verified artifacts OK: thumbs={len(thumbs)}, candidates={cnt}')"

EXPOSE 8000

# Single uvicorn worker to stay within Render 512 MB runtime memory limit
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
