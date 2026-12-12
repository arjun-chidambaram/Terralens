"""FastAPI endpoint serving the exact computed reports/evaluation.json report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.config import EVAL_REPORT_PATH


router = APIRouter(prefix="/eval", tags=["evaluation"])


@router.get("/report")
def get_eval_report(request: Request) -> dict[str, Any]:
    """Return the exact parsed JSON produced by scripts/evaluate.py, or 404 if absent."""
    report_path: Path = getattr(
        request.app.state, "eval_report_path", EVAL_REPORT_PATH
    )
    if not report_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Evaluation report not generated yet. Run .venv\\Scripts\\python.exe scripts/tasks.py eval.",
        )
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to parse evaluation report at {report_path.name}: {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=500,
            detail="Evaluation report JSON must be an object.",
        )
    return data
