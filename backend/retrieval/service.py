"""Offline semantic and visual retrieval service for TerraLens."""

from __future__ import annotations

import io
import json
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator
from rasterio.io import MemoryFile

from backend.db import get_connection
from backend.ingest.embedder import EmbedderProtocol
from backend.ingest.index import INDEX_META_NAME, TierMismatchError, VectorIndex


class RetrievalError(Exception):
    """Base error for clean HTTP error translation in retrieval endpoints."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class SearchFilters(BaseModel):
    bbox: list[float] | None = Field(
        default=None,
        description="[west, south, east, north] bounding box in archive CRS",
    )
    date_from: str | None = Field(default=None, description="Inclusive ISO date/datetime")
    date_to: str | None = Field(default=None, description="Inclusive ISO date/datetime")
    sensor: str | None = Field(default=None, description="Sensor filter (e.g. SensorA)")
    max_cloud_fraction: float | None = Field(
        default=None,
        description="Maximum allowed cloud fraction in [0.0, 1.0]",
    )

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 4:
            raise ValueError("bbox must have exactly 4 numbers: [west, south, east, north]")
        west, south, east, north = v
        if not all(np.isfinite(x) for x in v):
            raise ValueError("bbox coordinates must be finite numbers")
        if west >= east or south >= north:
            raise ValueError("bbox requires west < east and south < north")
        return [float(west), float(south), float(east), float(north)]

    @field_validator("max_cloud_fraction")
    @classmethod
    def validate_cloud(cls, v: float | None) -> float | None:
        if v is None:
            return None
        if not np.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError("max_cloud_fraction must be between 0.0 and 1.0")
        return float(v)

    @field_validator("date_from", "date_to")
    @classmethod
    def validate_date_str(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        _parse_iso_date(v)
        return v


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=12, ge=1, le=100)
    filters: SearchFilters | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("query must be a non-empty string")
        return cleaned


def _parse_iso_date(raw: str) -> date:
    text = raw.strip()
    if len(text) == 10:
        return date.fromisoformat(text)
    normalized = text.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized).date()


def validate_date_range(filters: SearchFilters) -> tuple[date | None, date | None]:
    d_from = _parse_iso_date(filters.date_from) if filters.date_from else None
    d_to = _parse_iso_date(filters.date_to) if filters.date_to else None
    if d_from and d_to and d_from > d_to:
        raise RetrievalError("date_from cannot be after date_to", status_code=400)
    return d_from, d_to


def _load_index_checked(index_dir: Path, embedder: EmbedderProtocol) -> VectorIndex:
    meta_path = index_dir / INDEX_META_NAME
    if not meta_path.is_file():
        raise RetrievalError(
            "Vector index not found. Run scripts/ingest.py first.",
            status_code=503,
        )
    try:
        return VectorIndex.load(
            index_dir,
            expected_tier=embedder.tier_id,
            expected_dim=embedder.dim,
            expected_model=embedder.model_name,
        )
    except TierMismatchError as exc:
        raise RetrievalError(str(exc), status_code=409) from exc
    except Exception as exc:
        raise RetrievalError(f"Failed to load vector index: {exc}", status_code=500) from exc


def _row_matches_filters(
    row: Any,
    filters: SearchFilters | None,
    d_from: date | None,
    d_to: date | None,
) -> bool:
    if filters is None:
        return True
    if filters.sensor and str(row["sensor"] or "").lower() != filters.sensor.strip().lower():
        return False
    if filters.max_cloud_fraction is not None:
        if float(row["cloud_fraction"]) > filters.max_cloud_fraction + 1e-9:
            return False
    if d_from is not None or d_to is not None:
        row_date = _parse_iso_date(str(row["captured_at"]))
        if d_from is not None and row_date < d_from:
            return False
        if d_to is not None and row_date > d_to:
            return False
    if filters.bbox is not None:
        w, s, e, n = filters.bbox
        rx0, ry0, rx1, ry1 = (
            float(row["x_min"]),
            float(row["y_min"]),
            float(row["x_max"]),
            float(row["y_max"]),
        )
        # Disjoint check
        if rx1 <= w or rx0 >= e or ry1 <= s or ry0 >= n:
            return False
    return True


def _thumbnail_url_for_row(row: Any) -> str:
    scene_id = str(row["scene_id"])
    tile_id = str(row["id"])
    return f"/thumbnails/{scene_id}/{tile_id}.png"


def _format_tile_hit(row: Any, score: float) -> dict[str, Any]:
    return {
        "tile_id": str(row["id"]),
        "scene_id": str(row["scene_id"]),
        "cell_id": str(row["cell_id"]),
        "score": round(float(score), 6),
        "thumbnail_url": _thumbnail_url_for_row(row),
        "bounds": [
            float(row["x_min"]),
            float(row["y_min"]),
            float(row["x_max"]),
            float(row["y_max"]),
        ],
        "pixel_bounds": [
            int(row["px_x_min"]),
            int(row["px_y_min"]),
            int(row["px_x_max"]),
            int(row["px_y_max"]),
        ],
        "crs": str(row["crs"]),
        "acquisition_date": str(row["captured_at"]),
        "sensor": str(row["sensor"] or "Unknown"),
        "cloud_fraction": float(row["cloud_fraction"]),
        "valid_pixel_fraction": float(row["valid_pixel_fraction"]),
        "dataset": str(row["source_label"] or "Local archive"),
    }


def _execute_vector_search(
    *,
    query_vec: np.ndarray,
    query_label: str,
    mode: str,
    top_k: int,
    filters: SearchFilters | None,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
    exclude_tile_id: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if filters is not None:
        d_from, d_to = validate_date_range(filters)
    else:
        d_from, d_to = None, None

    vector_index = _load_index_checked(index_dir, embedder)
    if vector_index.ntotal == 0:
        return {
            "query": query_label,
            "mode": mode,
            "embedder_tier": embedder.tier_id,
            "index_backend": vector_index.backend,
            "total_candidates": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "results": [],
        }

    ranked_hits = vector_index.search(query_vec, k=vector_index.ntotal)

    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT t.*, s.source_label
            FROM tiles t
            JOIN scenes s ON s.id = t.scene_id
            WHERE t.faiss_id IS NOT NULL
            """
        ).fetchall()
    finally:
        conn.close()

    by_fid = {int(r["faiss_id"]): r for r in rows}

    matched: list[dict[str, Any]] = []
    for fid, score in ranked_hits:
        row = by_fid.get(fid)
        if row is None:
            continue
        if exclude_tile_id and str(row["id"]) == exclude_tile_id:
            continue
        if not _row_matches_filters(row, filters, d_from, d_to):
            continue
        matched.append(_format_tile_hit(row, score))

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": query_label,
        "mode": mode,
        "embedder_tier": embedder.tier_id,
        "index_backend": vector_index.backend,
        "total_candidates": len(matched),
        "latency_ms": latency_ms,
        "results": matched[:top_k],
    }


def search_by_text(
    req: TextSearchRequest,
    *,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
) -> dict[str, Any]:
    q_vec = embedder.embed_text(req.query)
    return _execute_vector_search(
        query_vec=q_vec,
        query_label=req.query,
        mode="text",
        top_k=req.top_k,
        filters=req.filters,
        db_path=db_path,
        index_dir=index_dir,
        embedder=embedder,
    )


def _decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        raise RetrievalError("Uploaded image file is empty", status_code=400)

    # First try GeoTIFF / rasterio in memory so 4-band uploads retain NIR
    try:
        with MemoryFile(raw_bytes) as memfile:
            with memfile.open() as src:
                arr = src.read()
                if arr.ndim == 3 and arr.shape[0] >= 1 and arr.shape[1] >= 8 and arr.shape[2] >= 8:
                    return arr
    except Exception:
        pass

    # Fallback to PIL for PNG/JPEG/WEBP uploads (scale 8-bit 0..255 -> 0..10000)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            arr_hwc = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise RetrievalError(
            "Unsupported or unreadable image file", status_code=400
        ) from exc

    if arr_hwc.shape[0] < 8 or arr_hwc.shape[1] < 8:
        raise RetrievalError("Uploaded image must be at least 8x8 pixels", status_code=400)

    scaled = np.transpose(arr_hwc, (2, 0, 1)) * (10000.0 / 255.0)
    return scaled.astype(np.float32)


def search_by_tile_id(
    tile_id: str,
    *,
    top_k: int,
    filters: SearchFilters | None,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
    exclude_self: bool = True,
) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT t.id, t.scene_id, t.px_x_min, t.px_y_min, t.px_x_max, t.px_y_max,
                   s.file_path AS scene_path
            FROM tiles t
            JOIN scenes s ON s.id = t.scene_id
            WHERE t.id = ?
            """,
            (tile_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise RetrievalError(f"Tile not found: {tile_id}", status_code=404)

    scene_path = Path(str(row["scene_path"]))
    if not scene_path.is_file():
        raise RetrievalError(
            f"Source scene file missing for tile {tile_id}", status_code=404
        )

    with rasterio.open(scene_path) as src:
        window = rasterio.windows.Window.from_slices(
            (int(row["px_y_min"]), int(row["px_y_max"])),
            (int(row["px_x_min"]), int(row["px_x_max"])),
        )
        tile_arr = src.read(window=window)

    q_vec = embedder.embed_tile(tile_arr)
    return _execute_vector_search(
        query_vec=q_vec,
        query_label=f"tile:{tile_id}",
        mode="image",
        top_k=top_k,
        filters=filters,
        db_path=db_path,
        index_dir=index_dir,
        embedder=embedder,
        exclude_tile_id=tile_id if exclude_self else None,
    )


def search_by_uploaded_image(
    raw_bytes: bytes,
    filename: str,
    *,
    top_k: int,
    filters: SearchFilters | None,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
) -> dict[str, Any]:
    arr = _decode_uploaded_image(raw_bytes)
    q_vec = embedder.embed_tile(arr)
    return _execute_vector_search(
        query_vec=q_vec,
        query_label=f"upload:{filename}",
        mode="image",
        top_k=top_k,
        filters=filters,
        db_path=db_path,
        index_dir=index_dir,
        embedder=embedder,
    )


def get_archive_extent(db_path: Path) -> dict[str, Any]:
    """Return archive CRS, aggregate bounds, available sensors, and date bounds."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT bounds_json, crs, sensor, captured_at, source_label
            FROM scenes
            ORDER BY captured_at ASC
            """
        ).fetchall()
        tile_rows = conn.execute(
            """
            SELECT id, scene_id, cell_id, x_min, y_min, x_max, y_max,
                   sensor, captured_at, cloud_fraction
            FROM tiles
            ORDER BY scene_id, row_idx, col_idx
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return {
            "crs": "EPSG:32643",
            "bounds": [500000.0, 2993856.0, 506144.0, 3000000.0],
            "sensors": [],
            "date_min": None,
            "date_max": None,
            "datasets": [],
            "tiles": [],
        }

    all_bounds = [json.loads(r["bounds_json"]) for r in rows if r["bounds_json"]]
    west = min(b[0] for b in all_bounds)
    south = min(b[1] for b in all_bounds)
    east = max(b[2] for b in all_bounds)
    north = max(b[3] for b in all_bounds)
    sensors = sorted({str(r["sensor"]) for r in rows if r["sensor"]})
    dates = sorted({str(r["captured_at"])[:10] for r in rows if r["captured_at"]})
    datasets = sorted({str(r["source_label"]) for r in rows if r["source_label"]})

    return {
        "crs": str(rows[0]["crs"] or "EPSG:32643"),
        "bounds": [west, south, east, north],
        "sensors": sensors,
        "date_min": dates[0] if dates else None,
        "date_max": dates[-1] if dates else None,
        "datasets": datasets,
        "tiles": [
            {
                "tile_id": str(tr["id"]),
                "scene_id": str(tr["scene_id"]),
                "cell_id": str(tr["cell_id"]),
                "bounds": [
                    float(tr["x_min"]),
                    float(tr["y_min"]),
                    float(tr["x_max"]),
                    float(tr["y_max"]),
                ],
                "sensor": str(tr["sensor"] or "Unknown"),
                "acquisition_date": str(tr["captured_at"]),
                "cloud_fraction": float(tr["cloud_fraction"]),
            }
            for tr in tile_rows
        ],
    }
