"""FastAPI endpoints for audit logs and model/dataset provenance."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from backend.audit.service import build_provenance_snapshot, query_audit_logs
from backend.config import CHANGE_THRESHOLD_PATH


router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("/logs")
def get_audit_logs(
    request: Request,
    decision: str | None = Query(default=None),
    candidate_id: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
) -> dict[str, Any]:
    return query_audit_logs(
        request.app.state.db_path,
        decision=decision,
        candidate_id=candidate_id,
        event_type=event_type,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )


@router.get("/provenance")
def get_audit_provenance(request: Request) -> dict[str, Any]:
    threshold_path = getattr(
        request.app.state, "change_threshold_path", CHANGE_THRESHOLD_PATH
    )
    return build_provenance_snapshot(
        request.app.state.db_path,
        embedder_info=request.app.state.embedder_info,
        index_dir=request.app.state.index_dir,
        change_threshold_path=threshold_path,
    )
