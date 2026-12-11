"""GeoTIFF / COG reader for TerraLens offline ingestion."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import Affine


@dataclass(frozen=True)
class SceneData:
    scene_id: str
    name: str
    path: Path
    sha256: str
    sensor: str
    captured_at: str
    dataset: str
    crs: str
    transform: Affine
    bounds: tuple[float, float, float, float]
    width: int
    height: int
    bands: int
    nodata: float | None
    array: np.ndarray  # shape: (C, H, W), uint16 or numeric


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in fixed-size chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_scene(
    tif_path: Path,
    manifest_entry: dict[str, Any] | None = None,
) -> SceneData:
    """Read a GeoTIFF/COG scene and normalize metadata for tiling."""
    resolved = tif_path.resolve()
    sha256 = compute_sha256(resolved)

    with rasterio.open(resolved) as src:
        tags = src.tags()
        array = src.read()
        crs_str = src.crs.to_string() if src.crs else "EPSG:32643"
        bounds = (
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
        )
        scene_id = (
            (manifest_entry or {}).get("id")
            or tags.get("SCENE_ID")
            or resolved.stem.split("_")[0]
        )
        sensor = (
            (manifest_entry or {}).get("sensor")
            or tags.get("SENSOR")
            or "Unknown"
        )
        captured_at = (
            (manifest_entry or {}).get("datetime")
            or tags.get("ACQUISITION_DATETIME")
            or "1970-01-01T00:00:00Z"
        )
        dataset = tags.get("DATASET") or "Local archive"

        return SceneData(
            scene_id=str(scene_id),
            name=resolved.stem,
            path=resolved,
            sha256=sha256,
            sensor=str(sensor),
            captured_at=str(captured_at),
            dataset=str(dataset),
            crs=crs_str,
            transform=src.transform,
            bounds=bounds,
            width=int(src.width),
            height=int(src.height),
            bands=int(src.count),
            nodata=float(src.nodata) if src.nodata is not None else None,
            array=array,
        )
