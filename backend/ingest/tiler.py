"""Deterministic tiling, Part 1 cell mapping, geo bounds, and thumbnail export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rasterio.transform import Affine, xy


TILE_SIZE_PX = 256
TILE_OVERLAP_PX = 32
PART1_CELL_SIZE_PX = 256
PART1_GRID_N = 4


@dataclass(frozen=True)
class TileRecord:
    tile_id: str
    scene_id: str
    row_idx: int
    col_idx: int
    px_x_min: int
    px_y_min: int
    px_x_max: int
    px_y_max: int
    cell_id: str
    cells: list[str]
    crs: str
    geo_bounds: tuple[float, float, float, float]  # (west, south, east, north)
    footprint: dict[str, Any]
    captured_at: str
    sensor: str
    valid_pixel_fraction: float
    cloud_fraction: float
    source_sha256: str
    thumbnail_path: Path
    array: np.ndarray  # (C, H, W)


def _axis_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than tile_size")
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def compute_tile_windows(
    width: int,
    height: int,
    tile_size: int = TILE_SIZE_PX,
    overlap: int = TILE_OVERLAP_PX,
) -> list[tuple[int, int, int, int, int, int]]:
    """Return (row_idx, col_idx, x_min, y_min, x_max, y_max) windows."""
    xs = _axis_starts(width, tile_size, overlap)
    ys = _axis_starts(height, tile_size, overlap)
    windows: list[tuple[int, int, int, int, int, int]] = []
    for r_idx, y0 in enumerate(ys):
        y1 = min(height, y0 + tile_size)
        for c_idx, x0 in enumerate(xs):
            x1 = min(width, x0 + tile_size)
            windows.append((r_idx, c_idx, x0, y0, x1, y1))
    return windows


def match_part1_cells(
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    cell_size: int = PART1_CELL_SIZE_PX,
    grid_n: int = PART1_GRID_N,
) -> tuple[str, list[str]]:
    """Return (primary_cell_id, overlapping_cell_ids) against Part 1 4x4 grid."""
    best_cell = "r0c0"
    best_area = -1
    overlapping: list[str] = []

    for row in range(grid_n):
        cy0, cy1 = row * cell_size, (row + 1) * cell_size
        iy = min(y_max, cy1) - max(y_min, cy0)
        if iy <= 0:
            continue
        for col in range(grid_n):
            cx0, cx1 = col * cell_size, (col + 1) * cell_size
            ix = min(x_max, cx1) - max(x_min, cx0)
            if ix <= 0:
                continue
            area = ix * iy
            cid = f"r{row}c{col}"
            overlapping.append(cid)
            if area > best_area:
                best_area = area
                best_cell = cid

    return best_cell, overlapping


def compute_geo_bounds_and_footprint(
    transform: Affine,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    """Compute (west, south, east, north) and GeoJSON Polygon footprint."""
    west, north = xy(transform, y_min, x_min, offset="ul")
    east, south = xy(transform, y_max - 1, x_max - 1, offset="lr")
    w_f, s_f, e_f, n_f = float(west), float(south), float(east), float(north)
    if w_f > e_f:
        w_f, e_f = e_f, w_f
    if s_f > n_f:
        s_f, n_f = n_f, s_f

    footprint = {
        "type": "Polygon",
        "coordinates": [
            [
                [w_f, n_f],
                [e_f, n_f],
                [e_f, s_f],
                [w_f, s_f],
                [w_f, n_f],
            ]
        ],
    }
    return (w_f, s_f, e_f, n_f), footprint


def compute_valid_and_cloud_fractions(
    tile_arr: np.ndarray,
    nodata: float | None = None,
) -> tuple[float, float]:
    """Compute valid_pixel_fraction and cloud_fraction for a (C, H, W) tile."""
    arr = tile_arr.astype(np.float32, copy=False)
    valid = np.all(np.isfinite(arr), axis=0)
    if nodata is not None:
        valid &= np.all(arr != nodata, axis=0)

    total_px = float(valid.size)
    valid_count = int(np.count_nonzero(valid))
    if total_px == 0 or valid_count == 0:
        return 0.0, 0.0

    valid_fraction = float(valid_count) / total_px

    r = arr[0]
    g = arr[1] if arr.shape[0] > 1 else arr[0]
    b = arr[2] if arr.shape[0] > 2 else arr[0]
    if arr.shape[0] >= 4:
        nir = arr[3]
        cloud_px = valid & (r > 6000.0) & (g > 6000.0) & (b > 6000.0) & (nir > 6000.0)
    else:
        cloud_px = valid & (r > 6000.0) & (g > 6000.0) & (b > 6000.0)

    cloud_fraction = float(np.count_nonzero(cloud_px)) / float(valid_count)
    return round(valid_fraction, 6), round(cloud_fraction, 6)


def save_tile_thumbnail(tile_arr: np.ndarray, out_path: Path) -> Path:
    """Save 2nd-98th percentile contrast-stretched RGB PNG thumbnail."""
    rgb = tile_arr[:3].astype(np.float32)
    if rgb.shape[0] < 3:
        rgb = np.repeat(rgb[:1], 3, axis=0)
    _, h, w = rgb.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        lo, hi = np.percentile(rgb[c], (2.0, 98.0))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((rgb[c] - lo) / (hi - lo), 0.0, 1.0)
        out[:, :, c] = (norm * 255.0).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGB").save(out_path, "PNG")
    return out_path
