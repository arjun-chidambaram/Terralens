"""FastAPI routes for semantic and visual tile retrieval."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError

from backend.retrieval.service import (
    RetrievalError,
    SearchFilters,
    TextSearchRequest,
    get_archive_extent,
    search_by_text,
    search_by_tile_id,
    search_by_uploaded_image,
)


router = APIRouter(tags=["retrieval"])


@router.get("/search/extent")
def search_extent(request: Request) -> dict[str, Any]:
    return get_archive_extent(request.app.state.db_path)


@router.post("/search/text")
def post_search_text(body: TextSearchRequest, request: Request) -> dict[str, Any]:
    try:
        return search_by_text(
            body,
            db_path=request.app.state.db_path,
            index_dir=request.app.state.index_dir,
            embedder=request.app.state.embedder,
        )
    except RetrievalError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/search/image")
async def post_search_image(request: Request) -> dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()

    tile_id: str | None = None
    top_k = 12
    exclude_self = True
    filters: SearchFilters | None = None
    upload_bytes: bytes | None = None
    upload_name = "upload.png"

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            raw_tile_id = form.get("tile_id")
            if isinstance(raw_tile_id, str) and raw_tile_id.strip():
                tile_id = raw_tile_id.strip()

            raw_top_k = form.get("top_k")
            if isinstance(raw_top_k, str) and raw_top_k.strip():
                top_k = int(raw_top_k)

            raw_exclude = form.get("exclude_self")
            if isinstance(raw_exclude, str) and raw_exclude.strip():
                exclude_self = raw_exclude.strip().lower() not in {"false", "0", "no"}

            raw_filters = form.get("filters")
            if isinstance(raw_filters, str) and raw_filters.strip():
                filters = SearchFilters.model_validate(json.loads(raw_filters))

            file_obj = form.get("file")
            if file_obj is not None and hasattr(file_obj, "read"):
                upload_bytes = await file_obj.read()
                upload_name = getattr(file_obj, "filename", None) or "upload.png"
        else:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise RetrievalError("Request body must be a JSON object", status_code=400)
            raw_tid = payload.get("tile_id")
            if isinstance(raw_tid, str) and raw_tid.strip():
                tile_id = raw_tid.strip()
            if "top_k" in payload and payload["top_k"] is not None:
                top_k = int(payload["top_k"])
            if "exclude_self" in payload and payload["exclude_self"] is not None:
                exclude_self = bool(payload["exclude_self"])
            if payload.get("filters") is not None:
                filters = SearchFilters.model_validate(payload["filters"])
    except RetrievalError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except (ValueError, TypeError, json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid search parameters: {exc}") from exc

    if top_k < 1 or top_k > 100:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 100")

    try:
        if upload_bytes is not None:
            return search_by_uploaded_image(
                upload_bytes,
                upload_name,
                top_k=top_k,
                filters=filters,
                db_path=request.app.state.db_path,
                index_dir=request.app.state.index_dir,
                embedder=request.app.state.embedder,
            )
        if tile_id is not None:
            return search_by_tile_id(
                tile_id,
                top_k=top_k,
                filters=filters,
                db_path=request.app.state.db_path,
                index_dir=request.app.state.index_dir,
                embedder=request.app.state.embedder,
                exclude_self=exclude_self,
            )
        raise RetrievalError(
            "Provide either tile_id or an uploaded image file.", status_code=400
        )
    except RetrievalError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
