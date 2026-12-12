"""Configuration for the TerraLens offline backend."""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SCENES_DIR = DATA_DIR / "scenes"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
INDEX_DIR = DATA_DIR / "index"
CHANGE_MEDIA_DIR = DATA_DIR / "change_media"
MODELS_DIR = BASE_DIR / "models"
CHANGE_THRESHOLD_PATH = MODELS_DIR / "change_threshold.json"
REPORTS_DIR = BASE_DIR / "reports"
EVAL_REPORT_PATH = REPORTS_DIR / "evaluation.json"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"


def get_db_path() -> Path:
    """Return the configured SQLite database path."""
    override = os.environ.get("TERRALENS_DB_PATH")
    if override:
        return Path(override)
    return DATA_DIR / "terralens.db"


NETWORK_CHECK_HOST = os.environ.get("TERRALENS_NET_HOST", "1.1.1.1")
NETWORK_CHECK_PORT = int(os.environ.get("TERRALENS_NET_PORT", "443"))
NETWORK_CHECK_TIMEOUT_S = float(os.environ.get("TERRALENS_NET_TIMEOUT", "2.0"))
