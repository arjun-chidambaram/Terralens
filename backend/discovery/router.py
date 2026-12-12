"""FastAPI endpoints for unsupervised Discovery clustering and similar site lookup."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from backend.discovery.service import (
    DiscoveryError,
    compute_discovery_clusters,
    find_similar_sites,
)


router = APIRouter(prefix="/discovery", tags=["discovery"])


@router.get("/clusters")
def get_discovery_clusters(
    request: Request,
    scene_id: str | None = Query(default=None),
    sensor: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return compute_discovery_clusters(
            db_path=request.app.state.db_path,
            index_dir=request.app.state.index_dir,
            embedder=request.app.state.embedder,
            scene_id=scene_id,
            sensor=sensor,
        )
    except DiscoveryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/similar")
def get_discovery_similar(
    request: Request,
    tile_id: str | None = Query(default=None),
    candidate_id: str | None = Query(default=None),
    top_k: int = Query(default=8, ge=1, le=30),
) -> dict[str, Any]:
    try:
        return find_similar_sites(
            db_path=request.app.state.db_path,
            index_dir=request.app.state.index_dir,
            embedder=request.app.state.embedder,
            tile_id=tile_id,
            candidate_id=candidate_id,
            top_k=top_k,
        )
    except DiscoveryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
