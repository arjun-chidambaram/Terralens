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

# OpenMP runtime needed by scikit-learn and faiss-cpu on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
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

# Build synthetic archive, SQLite DB, thumbnails, vector index, cached change candidates, and evaluation report
RUN mkdir -p data models reports \
    && python scripts/make_demo_data.py --out data --seed 42 \
    && python scripts/ingest.py \
    && python -c "from backend.change.config import ChangeAnalysisConfig; from backend.change.pipeline import run_change_analysis; from backend.config import CHANGE_MEDIA_DIR, CHANGE_THRESHOLD_PATH, MODELS_DIR, get_db_path; from backend.ingest.embedder import select_embedder; run_change_analysis(db_path=get_db_path(), media_dir=CHANGE_MEDIA_DIR, embedder=select_embedder(MODELS_DIR), config=ChangeAnalysisConfig.from_threshold_file(CHANGE_THRESHOLD_PATH), persist=True)" \
    && python scripts/evaluate.py

EXPOSE 8000

# Single uvicorn worker to stay within Render 512 MB runtime memory limit
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
