"""Tests for Part 10: Render Docker packaging, hosted-demo banner, and live endpoints."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.config import (
    BASE_DIR,
    CHANGE_MEDIA_DIR,
    CHANGE_THRESHOLD_PATH,
    EVAL_REPORT_PATH,
    FRONTEND_DIST_DIR,
    INDEX_DIR,
    MODELS_DIR,
    THUMBNAILS_DIR,
    get_db_path,
)
from backend.main import create_app


DOCKERFILE_PATH = BASE_DIR / "Dockerfile"
DOCKERIGNORE_PATH = BASE_DIR / ".dockerignore"
RENDER_YAML_PATH = BASE_DIR / "render.yaml"


def test_dockerfile_dockerignore_and_render_yaml_static_review() -> None:
    assert DOCKERFILE_PATH.is_file()
    df = DOCKERFILE_PATH.read_text(encoding="utf-8")
    df_exec = "\n".join(
        line for line in df.splitlines() if not line.lstrip().startswith("#")
    )

    # Multi-stage Node (normal build) + Python 3.12-slim
    assert "FROM node:" in df_exec
    assert "RUN npm run build" in df_exec
    assert "build:preview" not in df_exec
    assert "FROM python:3.12-slim" in df_exec

    # Build-time archive generation, split RUN markers, verification step, and real uvicorn module entrypoint
    assert "scripts/make_demo_data.py" in df_exec
    assert "scripts/ingest.py" in df_exec
    assert "scripts/evaluate.py" in df_exec
    assert "[Build 1/5]" in df_exec and "[Build 5/5]" in df_exec
    assert "libexpat1" in df_exec and "libgomp1" in df_exec
    assert "imports ok" in df_exec and "models/change_threshold.json" in df_exec
    assert "data/terralens.db" in df_exec and "rglob('*.png')" in df_exec

    gi = (BASE_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "!models/change_threshold.json" in gi
    assert "!models/MODELS.md" in gi
    assert "uvicorn backend.main:app" in df_exec
    assert "--host 0.0.0.0" in df
    assert "${PORT:-8000}" in df
    assert "--workers 1" in df
    assert "TERRALENS_HOSTED_DEMO=1" in df

    # No torch/open_clip; faiss-cpu -> numpy fallback present
    assert "open_clip" not in df_exec
    assert "torch" not in df_exec
    assert "pip install" in df_exec and "faiss-cpu" in df_exec

    assert DOCKERIGNORE_PATH.is_file()
    di = DOCKERIGNORE_PATH.read_text(encoding="utf-8")
    for pattern in (".venv", "node_modules", ".git", "frontend/dist", "models"):
        assert pattern in di, f"Missing {pattern} in .dockerignore"

    assert RENDER_YAML_PATH.is_file()
    ry = RENDER_YAML_PATH.read_text(encoding="utf-8")
    assert "runtime: docker" in ry
    assert "healthCheckPath: /health" in ry
    assert "TERRALENS_HOSTED_DEMO" in ry


def test_hosted_demo_flag_default_off_and_enabled_via_env(monkeypatch) -> None:
    monkeypatch.delenv("TERRALENS_HOSTED_DEMO", raising=False)
    app_offline = create_app(
        network_checker=lambda: {"status": "OFFLINE", "detail": "Offline probe"},
    )
    with TestClient(app_offline) as client:
        info = client.get("/system/info").json()
        assert info["hosted_demo"] is False
        assert info["network_status"] == "OFFLINE"

    monkeypatch.setenv("TERRALENS_HOSTED_DEMO", "1")
    app_hosted = create_app(
        network_checker=lambda: {"status": "ONLINE", "detail": "Host probe ok"},
    )
    with TestClient(app_hosted) as client:
        info = client.get("/system/info").json()
        assert info["hosted_demo"] is True
        assert info["network_status"] == "ONLINE"


def test_normal_dist_has_hosted_banner_without_preview_snapshot_mode() -> None:
    js_files = list((FRONTEND_DIST_DIR / "assets").glob("*.js"))
    assert js_files
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in js_files)
    assert "Hosted demo on a Synthetic demo archive. The real TerraLens runs fully offline." in combined
    assert "Preview (static snapshot)" not in combined


def test_live_hosted_mode_backend_operations_work(monkeypatch) -> None:
    monkeypatch.setenv("TERRALENS_HOSTED_DEMO", "1")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db_copy = root / "terralens.db"
        shutil.copy2(get_db_path(), db_copy)
        idx_copy = root / "index"
        shutil.copytree(INDEX_DIR, idx_copy)
        media_copy = root / "change_media"
        shutil.copytree(CHANGE_MEDIA_DIR, media_copy)

        app = create_app(
            db_path=db_copy,
            frontend_dist_dir=FRONTEND_DIST_DIR,
            models_dir=MODELS_DIR,
            index_dir=idx_copy,
            thumbnails_dir=THUMBNAILS_DIR,
            change_media_dir=media_copy,
            change_threshold_path=CHANGE_THRESHOLD_PATH,
            eval_report_path=EVAL_REPORT_PATH,
            network_checker=lambda: {"status": "ONLINE", "detail": "Render online probe"},
        )
        with TestClient(app) as client:
            assert client.get("/health").json()["status"] == "ok"
            sys_info = client.get("/system/info").json()
            assert sys_info["hosted_demo"] is True
            assert sys_info["network_status"] == "ONLINE"

            # Text search
            t_res = client.post(
                "/search/text",
                json={"query": "newly built structures near a river", "top_k": 5},
            )
            assert t_res.status_code == 200
            assert len(t_res.json()["results"]) > 0

            # Image upload search
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (40, 120, 60)).save(buf, format="PNG")
            buf.seek(0)
            img_res = client.post(
                "/search/image",
                files={"file": ("chip.png", buf, "image/png")},
                data={"top_k": "5"},
            )
            assert img_res.status_code == 200
            assert len(img_res.json()["results"]) > 0

            # Change candidates & review confirm/reject/undo against live DB
            cands = client.get("/change/candidates").json()["candidates"]
            pending = [c for c in cands if c["status"] == "pending"]
            assert len(pending) > 0
            cid = pending[0]["id"]

            r_conf = client.post(f"/review/{cid}", json={"decision": "confirm", "note": "Live test"})
            assert r_conf.status_code == 200
            assert r_conf.json()["status"] == "approved"

            r_undo1 = client.post(f"/review/{cid}", json={"decision": "undo"})
            assert r_undo1.status_code == 200
            assert r_undo1.json()["status"] == "pending"

            r_rej = client.post(f"/review/{cid}", json={"decision": "reject", "note": "Reject test"})
            assert r_rej.status_code == 200
            assert r_rej.json()["status"] == "rejected"

            r_undo2 = client.post(f"/review/{cid}", json={"decision": "undo"})
            assert r_undo2.status_code == 200
            assert r_undo2.json()["status"] == "pending"

            # Exports
            geo = client.get("/export?format=geojson")
            assert geo.status_code == 200
            assert json.loads(geo.text)["type"] == "FeatureCollection"
            csv_res = client.get("/export?format=csv")
            assert csv_res.status_code == 200
            assert "candidate_id" in csv_res.text
