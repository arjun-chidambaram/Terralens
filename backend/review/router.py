"""FastAPI endpoints for analyst review queue, feedback decisions, and export."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from backend.config import CHANGE_THRESHOLD_PATH
from backend.review.service import (
    ReviewDecisionRequest,
    ReviewError,
    build_export_payload,
    compute_review_queue,
    submit_review_decision,
)


router = APIRouter(tags=["review"])


@router.get("/review/queue")
def get_review_queue(request: Request) -> dict[str, Any]:
    return compute_review_queue(
        db_path=request.app.state.db_path,
        index_dir=request.app.state.index_dir,
        embedder=request.app.state.embedder,
    )


@router.post("/review/{candidate_id}")
def post_review_decision(
    candidate_id: str,
    body: ReviewDecisionRequest,
    request: Request,
) -> dict[str, Any]:
    threshold_path = getattr(
        request.app.state, "change_threshold_path", CHANGE_THRESHOLD_PATH
    )
    try:
        return submit_review_decision(
            candidate_id,
            decision=body.decision,
            note=body.note,
            db_path=request.app.state.db_path,
            embedder_info=request.app.state.embedder_info,
            change_threshold_path=threshold_path,
        )
    except ReviewError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/export")
def get_export(
    request: Request,
    format: str = Query(default="geojson"),
    include_suppressed: bool = Query(default=False),
) -> Response:
    threshold_path = getattr(
        request.app.state, "change_threshold_path", CHANGE_THRESHOLD_PATH
    )
    try:
        content, media_type, filename = build_export_payload(
            db_path=request.app.state.db_path,
            fmt=format,
            embedder_info=request.app.state.embedder_info,
            change_threshold_path=threshold_path,
            include_suppressed=include_suppressed,
        )
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )
    except ReviewError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
