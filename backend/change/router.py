"""FastAPI endpoints for TerraLens multi-temporal change analysis."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from backend.config import CHANGE_THRESHOLD_PATH
from backend.change.config import ChangeAnalysisConfig
from backend.change.pipeline import (
    get_candidate_from_db,
    get_change_job,
    list_candidates_from_db,
    list_change_scenes_from_db,
    run_change_analysis,
    start_change_analysis_job,
)
from backend.retrieval.service import SearchFilters, validate_date_range


router = APIRouter(prefix="/change", tags=["change"])


class ChangeAnalyzeRequest(BaseModel):
    bbox: list[float] | None = Field(default=None)
    date_from: str | None = Field(default=None)
    date_to: str | None = Field(default=None)
    enable_registration: bool | None = Field(default=None)
    enable_normalization: bool | None = Field(default=None)
    enable_quality_masks: bool | None = Field(default=None)
    enable_seasonal_suppression: bool | None = Field(default=None)
    enable_persistence: bool | None = Field(default=None)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("bbox")
    @classmethod
    def check_bbox(cls, v: list[float] | None) -> list[float] | None:
        return SearchFilters.validate_bbox(v)

    @field_validator("date_from", "date_to")
    @classmethod
    def check_dates(cls, v: str | None) -> str | None:
        return SearchFilters.validate_date_str(v)


@router.get("/scenes")
def get_change_scenes(request: Request) -> dict[str, Any]:
    return list_change_scenes_from_db(request.app.state.db_path)


@router.post("/analyze")
def post_change_analyze(
    request: Request,
    body: ChangeAnalyzeRequest | None = None,
    async_mode: bool = Query(default=False, alias="async"),
) -> Any:
    req = body or ChangeAnalyzeRequest()
    if req.date_from or req.date_to:
        try:
            validate_date_range(
                SearchFilters(date_from=req.date_from, date_to=req.date_to)
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    threshold_path = getattr(
        request.app.state, "change_threshold_path", CHANGE_THRESHOLD_PATH
    )
    config = ChangeAnalysisConfig.from_threshold_file(
        threshold_path,
        enable_registration=req.enable_registration,
        enable_normalization=req.enable_normalization,
        enable_quality_masks=req.enable_quality_masks,
        enable_seasonal_suppression=req.enable_seasonal_suppression,
        enable_persistence=req.enable_persistence,
        confidence_threshold=req.confidence_threshold,
    )

    try:
        if async_mode:
            job = start_change_analysis_job(
                db_path=request.app.state.db_path,
                media_dir=request.app.state.change_media_dir,
                embedder=request.app.state.embedder,
                config=config,
                bbox=req.bbox,
                date_from=req.date_from,
                date_to=req.date_to,
            )
            return JSONResponse(status_code=202, content=job)
        return run_change_analysis(
            db_path=request.app.state.db_path,
            media_dir=request.app.state.change_media_dir,
            embedder=request.app.state.embedder,
            config=config,
            bbox=req.bbox,
            date_from=req.date_from,
            date_to=req.date_to,
            persist=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}")
def get_change_job_status(job_id: str) -> dict[str, Any]:
    job = get_change_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Change job not found: {job_id}")
    return job


@router.get("/candidates")
def get_change_candidates(
    request: Request,
    status: str | None = Query(default=None),
    change_type: str | None = Query(default=None),
    include_suppressed: bool = Query(default=True),
) -> dict[str, Any]:
    items = list_candidates_from_db(
        request.app.state.db_path,
        status=status,
        change_type=change_type,
        include_suppressed=include_suppressed,
    )
    return {
        "count": len(items),
        "reported_count": sum(1 for c in items if c["status"] != "suppressed"),
        "suppressed_count": sum(1 for c in items if c["status"] == "suppressed"),
        "candidates": items,
    }


@router.get("/candidates/{candidate_id}")
def get_change_candidate_detail(
    candidate_id: str,
    request: Request,
) -> dict[str, Any]:
    item = get_candidate_from_db(request.app.state.db_path, candidate_id)
    if item is None:
        raise HTTPException(
            status_code=404, detail=f"Change candidate not found: {candidate_id}"
        )
    return item
