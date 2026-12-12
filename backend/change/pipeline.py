"""Persistence, media rendering, and orchestration for TerraLens change analysis."""

from __future__ import annotations

import copy
import gc
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

from backend.change.config import ChangeAnalysisConfig
from backend.change.evidence import CELL_SIZE_PX, GRID_N
from backend.change.preprocess import ScenePreprocessed, preprocess_scenes
from backend.change.temporal import DetectedCandidate, analyze_timeseries
from backend.db import get_connection, init_db
from backend.ingest.embedder import EmbedderProtocol
from backend.ingest.reader import SceneData, read_scene


def _cell_bounds_geo(transform: Any, row: int, col: int) -> tuple[float, float, float, float]:
    x0, y0 = col * CELL_SIZE_PX, row * CELL_SIZE_PX
    x1, y1 = (col + 1) * CELL_SIZE_PX, (row + 1) * CELL_SIZE_PX
    w = float(transform.c + x0 * transform.a)
    e = float(transform.c + x1 * transform.a)
    n = float(transform.f + y0 * transform.e)
    s = float(transform.f + y1 * transform.e)
    return min(w, e), min(s, n), max(w, e), max(s, n)


def _cells_intersecting_bbox(
    transform: Any, bbox: list[float] | None
) -> list[tuple[int, int]] | None:
    if bbox is None:
        return None
    w, s, e, n = bbox
    cells: list[tuple[int, int]] = []
    for r in range(GRID_N):
        for c in range(GRID_N):
            cw, cs, ce, cn = _cell_bounds_geo(transform, r, c)
            if ce <= w or cw >= e or cn <= s or cs >= n:
                continue
            cells.append((r, c))
    return cells


def _stretch_cell_rgb(arr_01: np.ndarray, row: int, col: int) -> np.ndarray:
    y0, y1 = row * CELL_SIZE_PX, (row + 1) * CELL_SIZE_PX
    x0, x1 = col * CELL_SIZE_PX, (col + 1) * CELL_SIZE_PX
    rgb = arr_01[:3, y0:y1, x0:x1]
    out = np.zeros((CELL_SIZE_PX, CELL_SIZE_PX, 3), dtype=np.uint8)
    for b in range(3):
        lo, hi = np.percentile(rgb[b], (2.0, 98.0))
        if hi <= lo:
            hi = lo + 1e-4
        norm = np.clip((rgb[b] - lo) / (hi - lo), 0.0, 1.0)
        out[:, :, b] = (norm * 255.0).astype(np.uint8)
    return out


def _save_candidate_media(
    cand: DetectedCandidate,
    before_scene: ScenePreprocessed,
    after_scene: ScenePreprocessed,
    media_dir: Path,
) -> tuple[Path, Path, Path]:
    row = int(cand.cell_id[1])
    col = int(cand.cell_id[3])
    cand_dir = media_dir / cand.candidate_id
    cand_dir.mkdir(parents=True, exist_ok=True)

    before_rgb = _stretch_cell_rgb(before_scene.array_norm, row, col)
    after_rgb = _stretch_cell_rgb(after_scene.array_norm, row, col)

    before_path = cand_dir / "before.png"
    after_path = cand_dir / "after.png"
    overlay_path = cand_dir / "mask_overlay.png"

    Image.fromarray(before_rgb, mode="RGB").save(before_path, "PNG")
    Image.fromarray(after_rgb, mode="RGB").save(after_path, "PNG")

    # Mask overlay: highlight changed mask pixels in teal (reported) or amber (suppressed)
    overlay = after_rgb.astype(np.float32)
    mask = cand.change_mask
    tint = (
        np.array([45.0, 212.0, 191.0], dtype=np.float32)
        if cand.status == "pending"
        else np.array([245.0, 158.0, 11.0], dtype=np.float32)
    )
    if np.any(mask):
        overlay[mask] = overlay[mask] * 0.55 + tint * 0.45
        edge = binary_dilation(mask, structure=np.ones((3, 3))) & ~mask
        overlay[edge] = tint

    overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(overlay_img)
    x0, y0, x1, y1 = cand.pixel_bbox
    cx0, cy0 = x0 - col * CELL_SIZE_PX, y0 - row * CELL_SIZE_PX
    cx1, cy1 = x1 - col * CELL_SIZE_PX, y1 - row * CELL_SIZE_PX
    box_color = (45, 212, 191) if cand.status == "pending" else (245, 158, 11)
    draw.rectangle([max(0, cx0), max(0, cy0), min(255, cx1), min(255, cy1)], outline=box_color, width=2)
    overlay_img.save(overlay_path, "PNG")

    return before_path, after_path, overlay_path


_CACHE_LOCK = threading.Lock()
_ANALYZE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_LAST_PERSISTED_KEY: dict[str, tuple[Any, ...]] = {}
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}

_INSERT_CANDIDATE_SQL = """
INSERT INTO change_candidates (
    id, before_tile_id, after_tile_id,
    scene_before_id, scene_after_id, cell_id,
    change_score, confidence, change_type, status,
    suppression_reason, before_date, after_date,
    residual_shift_px, bbox_json, pixel_bbox_json,
    geometry_json, before_image_path, after_image_path,
    mask_overlay_path, explanation_json, config_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def clear_analyze_cache() -> None:
    """Clear in-memory /change/analyze result cache."""
    with _CACHE_LOCK:
        _ANALYZE_CACHE.clear()
        _LAST_PERSISTED_KEY.clear()


def sync_decision_in_cache(
    candidate_id: str,
    *,
    status: str,
    notes: str | None = None,
) -> None:
    """Keep cached /change/analyze entries synchronized with analyst review decisions."""
    with _CACHE_LOCK:
        for entry in _ANALYZE_CACHE.values():
            resp = entry.get("response")
            if isinstance(resp, dict):
                cands = resp.get("candidates")
                if isinstance(cands, list):
                    for cand in cands:
                        if cand.get("id") == candidate_id:
                            cand["status"] = status
                            cand["notes"] = notes
                    resp["reported_count"] = sum(
                        1 for c in cands if c.get("status") != "suppressed"
                    )
                    resp["suppressed_count"] = sum(
                        1 for c in cands if c.get("status") == "suppressed"
                    )
            updated_rows = []
            for row in entry.get("db_rows", []):
                if row and row[0] == candidate_id:
                    row_list = list(row)
                    # index 9 in _INSERT_CANDIDATE_SQL is status
                    row_list[9] = status
                    updated_rows.append(tuple(row_list))
                else:
                    updated_rows.append(row)
            entry["db_rows"] = updated_rows


def _scene_rows_for_window(
    db_path: Path,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, file_path, sensor, captured_at FROM scenes ORDER BY captured_at ASC"
        ).fetchall()
    finally:
        conn.close()

    selected: list[dict[str, Any]] = []
    for row in rows:
        dt_str = str(row["captured_at"])[:10]
        if date_from and dt_str < date_from[:10]:
            continue
        if date_to and dt_str > date_to[:10]:
            continue
        p = Path(str(row["file_path"]))
        if not p.is_file():
            continue
        selected.append(
            {
                "id": str(row["id"]),
                "file_path": str(p),
                "sensor": row["sensor"],
                "captured_at": row["captured_at"],
            }
        )
    return selected


def load_scenes_from_db(
    db_path: Path,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[SceneData]:
    """Load registered scenes from SQLite in chronological order (no ground-truth access)."""
    rows = _scene_rows_for_window(db_path, date_from=date_from, date_to=date_to)
    return [
        read_scene(
            Path(row["file_path"]),
            manifest_entry={
                "id": row["id"],
                "sensor": row["sensor"],
                "datetime": row["captured_at"],
            },
        )
        for row in rows
    ]


def _make_analyze_cache_key(
    *,
    db_path: Path,
    media_dir: Path,
    scene_rows: list[dict[str, Any]],
    bbox: list[float] | None,
    date_from: str | None,
    date_to: str | None,
    config: ChangeAnalysisConfig,
    persist: bool,
) -> tuple[Any, ...]:
    scenes_sig = tuple(
        (r["id"], r["file_path"], str(r["captured_at"])) for r in scene_rows
    )
    bbox_key = tuple(round(float(v), 6) for v in bbox) if bbox is not None else None
    cfg_key = tuple(sorted(config.to_dict().items()))
    return (
        str(db_path.resolve()),
        str(media_dir.resolve()),
        scenes_sig,
        bbox_key,
        date_from[:10] if date_from else None,
        date_to[:10] if date_to else None,
        cfg_key,
        bool(persist),
    )


def list_change_scenes_from_db(db_path: Path) -> dict[str, Any]:
    """Return ordered scene acquisitions with mean tile cloud fraction for the timeline."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                s.id AS scene_id,
                s.captured_at AS captured_at,
                s.sensor AS sensor,
                s.bounds_json AS bounds_json,
                s.is_synthetic AS is_synthetic,
                s.source_label AS source_label,
                COALESCE(AVG(t.cloud_fraction), 0.0) AS cloud_fraction,
                COUNT(t.id) AS tile_count
            FROM scenes s
            LEFT JOIN tiles t ON t.scene_id = s.id
            GROUP BY s.id
            ORDER BY s.captured_at ASC
            """
        ).fetchall()
    finally:
        conn.close()

    scenes_out: list[dict[str, Any]] = []
    for r in rows:
        bounds = None
        if r["bounds_json"]:
            try:
                parsed = json.loads(r["bounds_json"])
                if isinstance(parsed, list) and len(parsed) == 4:
                    bounds = [float(v) for v in parsed]
            except Exception:
                bounds = None
        scenes_out.append(
            {
                "scene_id": str(r["scene_id"]),
                "date": str(r["captured_at"]),
                "sensor": r["sensor"],
                "cloud_fraction": round(float(r["cloud_fraction"]), 4),
                "tile_count": int(r["tile_count"]),
                "bounds": bounds,
                "is_synthetic": bool(r["is_synthetic"]),
                "source_label": str(r["source_label"] or "Local archive"),
            }
        )
    return {
        "count": len(scenes_out),
        "scenes": scenes_out,
    }


def _emit_progress(
    progress_callback: Callable[[int, str, str], None] | None,
    percent: int,
    stage: str,
    stage_label: str,
) -> None:
    if progress_callback is not None:
        progress_callback(max(0, min(100, int(percent))), stage, stage_label)


def run_change_analysis(
    *,
    db_path: Path,
    media_dir: Path,
    embedder: EmbedderProtocol,
    config: ChangeAnalysisConfig,
    bbox: list[float] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    persist: bool = True,
    progress_callback: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end change analysis on ingested scenes and optionally persist to SQLite."""
    t0 = time.perf_counter()
    _emit_progress(progress_callback, 3, "loading", "Checking archive scenes & cache")
    scene_rows = _scene_rows_for_window(db_path, date_from=date_from, date_to=date_to)
    if len(scene_rows) < 2:
        raise ValueError("At least 2 scenes are required in the selected window for change analysis.")

    cache_key = _make_analyze_cache_key(
        db_path=db_path,
        media_dir=media_dir,
        scene_rows=scene_rows,
        bbox=bbox,
        date_from=date_from,
        date_to=date_to,
        config=config,
        persist=persist,
    )
    with _CACHE_LOCK:
        cached_entry = _ANALYZE_CACHE.get(cache_key)

    if cached_entry is not None:
        media_ok = all(Path(p).is_file() for p in cached_entry["media_paths"])
        if media_ok:
            if persist:
                db_key = str(db_path.resolve())
                conn = get_connection(db_path)
                try:
                    existing_count = int(
                        conn.execute("SELECT COUNT(*) FROM change_candidates").fetchone()[0]
                    )
                    need_restore = (
                        _LAST_PERSISTED_KEY.get(db_key) != cache_key
                        or existing_count != len(cached_entry["db_rows"])
                    )
                    if need_restore:
                        conn.execute("DELETE FROM change_candidates;")
                        if cached_entry["db_rows"]:
                            conn.executemany(_INSERT_CANDIDATE_SQL, cached_entry["db_rows"])
                        conn.commit()
                        with _CACHE_LOCK:
                            _LAST_PERSISTED_KEY[db_key] = cache_key
                finally:
                    conn.close()
            _emit_progress(progress_callback, 100, "cached", "Loaded cached change analysis")
            resp_copy = copy.deepcopy(cached_entry["response"])
            resp_copy["cached"] = True
            resp_copy["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return resp_copy

    analyzed_scenes_count = len(scene_rows)
    with rasterio.open(Path(scene_rows[0]["file_path"])) as src:
        first_transform = src.transform

    cells_filter = _cells_intersecting_bbox(first_transform, bbox)
    if cells_filter is not None and len(cells_filter) == 0:
        empty_resp = {
            "analyzed_scenes": analyzed_scenes_count,
            "reported_count": 0,
            "suppressed_count": 0,
            "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "config": config.to_dict(),
            "candidates": [],
        }
        with _CACHE_LOCK:
            _ANALYZE_CACHE[cache_key] = {
                "response": copy.deepcopy(empty_resp),
                "db_rows": [],
                "media_paths": [],
            }
        _emit_progress(progress_callback, 100, "completed", "No cells overlapped selection")
        return empty_resp

    scene_loaders = [
        (
            lambda r=row: read_scene(
                Path(r["file_path"]),
                manifest_entry={
                    "id": r["id"],
                    "sensor": r["sensor"],
                    "datetime": r["captured_at"],
                },
            )
        )
        for row in scene_rows
    ]
    preprocessed = preprocess_scenes(
        scene_loaders, config, progress_callback=progress_callback, release_inputs=True
    )
    gc.collect()
    by_id = {sc.scene_id: sc for sc in preprocessed}
    candidates = analyze_timeseries(
        preprocessed,
        embedder,
        config,
        cells_filter=cells_filter,
        progress_callback=progress_callback,
    )

    db_rows: list[tuple[Any, ...]] = []
    media_paths: list[str] = []
    if persist:
        _emit_progress(progress_callback, 90, "rendering", "Rendering imagery overlays & saving candidates")
        init_db(db_path)
        media_dir.mkdir(parents=True, exist_ok=True)
        conn = get_connection(db_path)
        try:
            tile_lookup: dict[tuple[str, str], str] = {}
            for tr in conn.execute("SELECT id, scene_id, cell_id FROM tiles").fetchall():
                key = (str(tr["scene_id"]), str(tr["cell_id"]))
                if key not in tile_lookup:
                    tile_lookup[key] = str(tr["id"])

            conn.execute("DELETE FROM change_candidates;")
            for cand in candidates:
                b_sc = by_id[cand.scene_before_id]
                a_sc = by_id[cand.scene_after_id]
                b_path, a_path, m_path = _save_candidate_media(cand, b_sc, a_sc, media_dir)
                media_paths.extend([b_path.as_posix(), a_path.as_posix(), m_path.as_posix()])

                before_tid = tile_lookup.get((cand.scene_before_id, cand.cell_id))
                after_tid = tile_lookup.get((cand.scene_after_id, cand.cell_id))
                footprint = {
                    "type": "Polygon",
                    "coordinates": [[
                        [cand.geo_bbox[0], cand.geo_bbox[3]],
                        [cand.geo_bbox[2], cand.geo_bbox[3]],
                        [cand.geo_bbox[2], cand.geo_bbox[1]],
                        [cand.geo_bbox[0], cand.geo_bbox[1]],
                        [cand.geo_bbox[0], cand.geo_bbox[3]],
                    ]],
                }
                row_vals = (
                    cand.candidate_id,
                    before_tid,
                    after_tid,
                    cand.scene_before_id,
                    cand.scene_after_id,
                    cand.cell_id,
                    cand.change_score,
                    cand.confidence,
                    cand.change_type,
                    cand.status,
                    cand.suppression_reason,
                    cand.before_date,
                    cand.after_date,
                    cand.residual_shift_px,
                    json.dumps(cand.geo_bbox),
                    json.dumps(list(cand.pixel_bbox)),
                    json.dumps(footprint),
                    b_path.as_posix(),
                    a_path.as_posix(),
                    m_path.as_posix(),
                    json.dumps(cand.explanation),
                    json.dumps(config.to_dict()),
                )
                db_rows.append(row_vals)
                conn.execute(_INSERT_CANDIDATE_SQL, row_vals)

            reported = sum(1 for c in candidates if c.status == "pending")
            suppressed = sum(1 for c in candidates if c.status == "suppressed")
            conn.execute(
                """
                INSERT INTO audit_log (event_type, actor, entity_type, entity_id, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "change.analyze",
                    "backend.change",
                    "change_candidates",
                    "batch",
                    json.dumps(
                        {
                            "analyzed_scenes": analyzed_scenes_count,
                            "reported_count": reported,
                            "suppressed_count": suppressed,
                            "config": config.to_dict(),
                        }
                    ),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    formatted = [format_candidate_summary(c) for c in candidates]
    response = {
        "analyzed_scenes": analyzed_scenes_count,
        "reported_count": sum(1 for c in candidates if c.status == "pending"),
        "suppressed_count": sum(1 for c in candidates if c.status == "suppressed"),
        "cached": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "config": config.to_dict(),
        "candidates": formatted,
    }
    with _CACHE_LOCK:
        _ANALYZE_CACHE[cache_key] = {
            "response": copy.deepcopy(response),
            "db_rows": db_rows,
            "media_paths": media_paths,
        }
        if persist:
            _LAST_PERSISTED_KEY[str(db_path.resolve())] = cache_key
    _emit_progress(progress_callback, 100, "completed", "Change analysis completed")
    return response


def start_change_analysis_job(
    *,
    db_path: Path,
    media_dir: Path,
    embedder: EmbedderProtocol,
    config: ChangeAnalysisConfig,
    bbox: list[float] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> dict[str, Any]:
    """Validate scene availability and launch background change analysis with progress."""
    scene_rows = _scene_rows_for_window(db_path, date_from=date_from, date_to=date_to)
    if len(scene_rows) < 2:
        raise ValueError("At least 2 scenes are required in the selected window for change analysis.")

    job_id = uuid.uuid4().hex[:16]
    job_record: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "percent": 2,
        "stage": "queued",
        "stage_label": "Starting multi-temporal analysis",
        "cached": False,
        "error": None,
        "result": None,
    }
    with _JOBS_LOCK:
        if len(_JOBS) >= 50:
            oldest_done = [
                k for k, v in _JOBS.items() if v["status"] in ("completed", "failed")
            ]
            for old_key in oldest_done[: max(0, len(_JOBS) - 40)]:
                _JOBS.pop(old_key, None)
        _JOBS[job_id] = job_record

    def _on_progress(percent: int, stage: str, stage_label: str) -> None:
        with _JOBS_LOCK:
            rec = _JOBS.get(job_id)
            if rec is None or rec["status"] in ("completed", "failed"):
                return
            rec["percent"] = percent
            rec["stage"] = stage
            rec["stage_label"] = stage_label

    def _worker() -> None:
        try:
            res = run_change_analysis(
                db_path=db_path,
                media_dir=media_dir,
                embedder=embedder,
                config=config,
                bbox=bbox,
                date_from=date_from,
                date_to=date_to,
                persist=True,
                progress_callback=_on_progress,
            )
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "completed"
                    rec["percent"] = 100
                    rec["cached"] = bool(res.get("cached", False))
                    rec["stage"] = "cached" if rec["cached"] else "completed"
                    rec["stage_label"] = (
                        "Loaded cached analysis" if rec["cached"] else "Analysis completed"
                    )
                    rec["result"] = res
        except Exception as exc:
            with _JOBS_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "failed"
                    rec["stage"] = "failed"
                    rec["stage_label"] = str(exc)
                    rec["error"] = str(exc)

    thread = threading.Thread(
        target=_worker, name=f"terralens-change-{job_id}", daemon=True
    )
    thread.start()
    return {
        "job_id": job_id,
        "status": "running",
        "percent": 2,
        "stage": "queued",
        "stage_label": "Starting multi-temporal analysis",
    }


def get_change_job(job_id: str) -> dict[str, Any] | None:
    """Fetch a deep snapshot of an async change analysis job."""
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        if rec is None:
            return None
        return copy.deepcopy(rec)


def format_candidate_summary(cand: DetectedCandidate) -> dict[str, Any]:
    return {
        "id": cand.candidate_id,
        "cell_id": cand.cell_id,
        "scene_before_id": cand.scene_before_id,
        "scene_after_id": cand.scene_after_id,
        "before_date": cand.before_date,
        "after_date": cand.after_date,
        "change_type": cand.change_type,
        "change_score": cand.change_score,
        "confidence": cand.confidence,
        "status": cand.status,
        "suppression_reason": cand.suppression_reason,
        "residual_shift_px": cand.residual_shift_px,
        "bbox": cand.geo_bbox,
        "pixel_bbox": list(cand.pixel_bbox),
        "before_image_url": f"/change-media/{cand.candidate_id}/before.png",
        "after_image_url": f"/change-media/{cand.candidate_id}/after.png",
        "mask_overlay_url": f"/change-media/{cand.candidate_id}/mask_overlay.png",
        "explanation": cand.explanation,
    }


def list_candidates_from_db(
    db_path: Path,
    *,
    status: str | None = None,
    change_type: str | None = None,
    include_suppressed: bool = True,
) -> list[dict[str, Any]]:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM change_candidates ORDER BY confidence DESC, id ASC"
        ).fetchall()
    finally:
        conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        if not include_suppressed and r["status"] == "suppressed":
            continue
        if status and r["status"] != status:
            continue
        if change_type and r["change_type"] != change_type:
            continue
        out.append(_row_to_dict(r))
    return out


def get_candidate_from_db(db_path: Path, candidate_id: str) -> dict[str, Any] | None:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM change_candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return _row_to_dict(row)


def _row_to_dict(row: Any) -> dict[str, Any]:
    cid = str(row["id"])
    return {
        "id": cid,
        "before_tile_id": row["before_tile_id"],
        "after_tile_id": row["after_tile_id"],
        "scene_before_id": row["scene_before_id"],
        "scene_after_id": row["scene_after_id"],
        "cell_id": row["cell_id"],
        "before_date": row["before_date"],
        "after_date": row["after_date"],
        "change_type": row["change_type"],
        "change_score": float(row["change_score"]),
        "confidence": float(row["confidence"]),
        "status": str(row["status"]),
        "suppression_reason": row["suppression_reason"],
        "residual_shift_px": float(row["residual_shift_px"])
        if row["residual_shift_px"] is not None
        else None,
        "bbox": json.loads(row["bbox_json"]) if row["bbox_json"] else None,
        "pixel_bbox": json.loads(row["pixel_bbox_json"]) if row["pixel_bbox_json"] else None,
        "geometry": json.loads(row["geometry_json"]) if row["geometry_json"] else None,
        "before_image_url": f"/change-media/{cid}/before.png",
        "after_image_url": f"/change-media/{cid}/after.png",
        "mask_overlay_url": f"/change-media/{cid}/mask_overlay.png",
        "explanation": json.loads(row["explanation_json"]) if row["explanation_json"] else {},
        "config": json.loads(row["config_json"]) if row["config_json"] else {},
        "notes": row["notes"],
        "created_at": row["created_at"],
    }
