"""FastAPI entrypoint for TerraLens."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.audit import audit_router
from backend.change import change_router
from backend.config import (
    CHANGE_MEDIA_DIR,
    CHANGE_THRESHOLD_PATH,
    EVAL_REPORT_PATH,
    FRONTEND_DIST_DIR,
    INDEX_DIR,
    MODELS_DIR,
    THUMBNAILS_DIR,
    get_db_path,
)
from backend.db import check_db_ready, init_db
from backend.discovery import discovery_router
from backend.evaluation import evaluation_router
from backend.ingest.embedder import select_embedder
from backend.retrieval import retrieval_router
from backend.review import review_router
from backend.system import build_system_info, check_network_status


logger = logging.getLogger(__name__)


def create_app(
    *,
    db_path: Path | None = None,
    frontend_dist_dir: Path | None = None,
    models_dir: Path | None = None,
    index_dir: Path | None = None,
    thumbnails_dir: Path | None = None,
    change_media_dir: Path | None = None,
    change_threshold_path: Path | None = None,
    eval_report_path: Path | None = None,
    network_checker: Callable[[], dict[str, Any]] = check_network_status,
) -> FastAPI:
    """Create and configure the TerraLens FastAPI application."""
    resolved_db_path = db_path or get_db_path()
    resolved_dist_dir = frontend_dist_dir or FRONTEND_DIST_DIR
    resolved_models_dir = models_dir or MODELS_DIR
    resolved_index_dir = index_dir or INDEX_DIR
    resolved_thumbnails_dir = thumbnails_dir or THUMBNAILS_DIR
    resolved_change_media_dir = change_media_dir or CHANGE_MEDIA_DIR
    resolved_change_threshold_path = change_threshold_path or CHANGE_THRESHOLD_PATH
    resolved_eval_report_path = eval_report_path or EVAL_REPORT_PATH

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        init_db(resolved_db_path)
        resolved_thumbnails_dir.mkdir(parents=True, exist_ok=True)
        resolved_change_media_dir.mkdir(parents=True, exist_ok=True)
        embedder = select_embedder(resolved_models_dir)
        embedder_info = embedder.info()
        logger.info(
            "Startup active embedder tier: %s (model=%s, dim=%s)",
            embedder_info["tier"],
            embedder_info["model_name"],
            embedder_info["dim"],
        )
        app.state.db_path = resolved_db_path
        app.state.index_dir = resolved_index_dir
        app.state.thumbnails_dir = resolved_thumbnails_dir
        app.state.change_media_dir = resolved_change_media_dir
        app.state.change_threshold_path = resolved_change_threshold_path
        app.state.eval_report_path = resolved_eval_report_path
        app.state.embedder = embedder
        app.state.embedder_info = embedder_info
        app.state.loaded_models = (
            []
            if embedder_info.get("fallback_active", True)
            else [
                {
                    "name": embedder_info["model_name"],
                    "role": embedder_info["tier"],
                    "fallback": False,
                }
            ]
        )
        app.state.network_check = network_checker()
        yield

    app = FastAPI(
        title="TerraLens API",
        version="0.1.0",
        description="Offline semantic retrieval and multi-temporal change analysis API.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        net_status = getattr(request.app.state, "network_check", {}).get(
            "status", "OFFLINE"
        )
        return {
            "status": "ok",
            "service": "terralens-api",
            "db_ready": check_db_ready(request.app.state.db_path),
            "network_status": net_status,
        }

    @app.get("/system/info")
    def system_info(request: Request) -> dict[str, Any]:
        return build_system_info(
            db_path=request.app.state.db_path,
            network_check=request.app.state.network_check,
            loaded_models=request.app.state.loaded_models,
            embedder_info=request.app.state.embedder_info,
        )

    app.include_router(retrieval_router)
    app.include_router(change_router)
    app.include_router(discovery_router)
    app.include_router(review_router)
    app.include_router(audit_router)
    app.include_router(evaluation_router)

    resolved_thumbnails_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/thumbnails",
        StaticFiles(directory=str(resolved_thumbnails_dir)),
        name="tile-thumbnails",
    )
    resolved_change_media_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/change-media",
        StaticFiles(directory=str(resolved_change_media_dir)),
        name="change-media",
    )

    if resolved_dist_dir.is_dir():
        assets_dir = resolved_dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        fonts_dir = resolved_dist_dir / "fonts"
        if fonts_dir.is_dir():
            app.mount(
                "/fonts",
                StaticFiles(directory=str(fonts_dir)),
                name="frontend-fonts",
            )

        dist_root = resolved_dist_dir.resolve()
        index_file = dist_root / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith(("api/", "search/", "thumbnails/", "change/", "change-media/")):
                raise HTTPException(status_code=404, detail="Route not found")
            if full_path:
                candidate = (dist_root / full_path).resolve()
                if (
                    candidate.is_relative_to(dist_root)
                    and candidate.is_file()
                ):
                    return FileResponse(candidate)
            if index_file.is_file():
                return FileResponse(index_file)
            raise HTTPException(status_code=404, detail="Frontend build not found")

    return app


app = create_app()
