"""Per-cell change evidence computation (spectral indices + Tier C embedding distance)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_opening
from skimage.measure import label, regionprops

from backend.change.config import ChangeAnalysisConfig
from backend.change.preprocess import ScenePreprocessed
from backend.ingest.embedder import EmbedderProtocol


CELL_SIZE_PX = 256
GRID_N = 4


@dataclass
class SpectralIndices:
    ndvi: np.ndarray
    ndwi: np.ndarray
    brightness: np.ndarray
    built_up: np.ndarray


@dataclass
class CellObservation:
    scene_idx: int
    scene_id: str
    captured_at: str
    sensor: str
    cell_id: str
    valid_fraction: float
    cloud_fraction: float
    shadow_fraction: float
    haze_fraction: float
    snow_fraction: float
    residual_shift_px: float
    change_mask: np.ndarray  # (256, 256) bool
    blob_area_px: int
    local_bbox: tuple[int, int, int, int] | None  # (x0, y0, x1, y1) in scene coords
    fused_score: float
    embedding_dist: float
    mean_d_ndvi: float
    mean_d_ndwi: float
    mean_d_bright: float
    mean_d_built: float
    mean_d_red: float
    mean_d_nir: float
    before_mean_ndvi: float
    after_mean_bright: float
    after_mean_ndvi: float
    aspect_ratio: float
    perimeter_complexity: float
    vegetation_only_ratio: float


def compute_indices(arr_01: np.ndarray) -> SpectralIndices:
    r, g, b, nir = arr_01[0], arr_01[1], arr_01[2], arr_01[3]
    ndvi = (nir - r) / (nir + r + 1e-4)
    ndwi = (g - nir) / (g + nir + 1e-4)
    brightness = (r + g + b) / 3.0
    built_up = (r + b - 2.0 * nir) / (r + b + 2.0 * nir + 1e-4)
    return SpectralIndices(
        ndvi=ndvi.astype(np.float32),
        ndwi=ndwi.astype(np.float32),
        brightness=brightness.astype(np.float32),
        built_up=built_up.astype(np.float32),
    )


def compute_pair_evidence(
    ref: ScenePreprocessed,
    cur: ScenePreprocessed,
    ref_idx_map: SpectralIndices,
    cur_idx_map: SpectralIndices,
    embedder: EmbedderProtocol,
    config: ChangeAnalysisConfig,
    *,
    scene_idx: int,
    cells_filter: list[tuple[int, int]] | None = None,
) -> dict[str, CellObservation]:
    """Compute per-cell evidence comparing `cur` against `ref`."""
    valid_both = ref.valid_mask & cur.valid_mask

    # Pixel-level reflectance & index deltas
    d_ndvi = cur_idx_map.ndvi - ref_idx_map.ndvi
    d_ndwi = cur_idx_map.ndwi - ref_idx_map.ndwi
    d_bright = cur_idx_map.brightness - ref_idx_map.brightness
    d_built = cur_idx_map.built_up - ref_idx_map.built_up
    d_r = cur.array_norm[0] - ref.array_norm[0]
    d_g = cur.array_norm[1] - ref.array_norm[1]
    d_b = cur.array_norm[2] - ref.array_norm[2]
    d_nir = cur.array_norm[3] - ref.array_norm[3]

    # Non-vegetation structural magnitude vs pure vegetation delta
    struct_mag = (
        0.95 * np.abs(d_built)
        + 0.90 * np.abs(d_ndwi)
        + 1.35 * np.abs(d_bright)
        + 0.90 * np.abs(d_b)
        + 0.65 * np.abs(d_r)
    )
    veg_delta_mag = np.abs(d_ndvi)

    # Change pixel indicator:
    # 1. Forest-to-bare clearance
    clearance_px = (
        (ref_idx_map.ndvi > 0.42)
        & (d_ndvi < -0.28)
        & (d_r > 0.10)
    )
    # 2. Water extent variation (at least one epoch has water-like NDWI > 0.02)
    water_px = (
        (np.abs(d_ndwi) > 0.24)
        & (np.abs(d_nir) > 0.08)
        & ((cur_idx_map.ndwi > 0.02) | (ref_idx_map.ndwi > 0.02))
    )
    # 3. Built-up construction (built_up increases or unmasked bright anomaly) or road darkening
    built_up_px = (
        (d_built > 0.095)
        & (d_ndvi < 0.05)
        & ((np.abs(d_r) > 0.055) | (np.abs(d_nir) > 0.055) | (d_built > 0.16))
    )
    bright_anomaly_px = (
        (d_bright > 0.18)
        & (d_r > 0.18)
        & (d_ndvi < 0.20)
    )
    road_dark_px = (
        (d_bright < -0.055)
        & (d_r < -0.055)
        & (d_nir < -0.055)
        & (cur_idx_map.brightness < 0.22)
        & (d_ndvi < 0.05)
    )

    raw_change = valid_both & (
        clearance_px | water_px | built_up_px | bright_anomaly_px | road_dark_px
    )

    cells_to_run = (
        cells_filter
        if cells_filter is not None
        else [(r, c) for r in range(GRID_N) for c in range(GRID_N)]
    )

    out: dict[str, CellObservation] = {}
    for row, col in cells_to_run:
        y0, y1 = row * CELL_SIZE_PX, (row + 1) * CELL_SIZE_PX
        x0, x1 = col * CELL_SIZE_PX, (col + 1) * CELL_SIZE_PX
        cell_id = f"r{row}c{col}"

        cell_valid = valid_both[y0:y1, x0:x1]
        valid_frac = float(np.mean(cur.valid_mask[y0:y1, x0:x1]))
        cloud_frac = float(np.mean(cur.cloud_mask[y0:y1, x0:x1]))
        shadow_frac = float(np.mean(cur.shadow_mask[y0:y1, x0:x1]))
        haze_frac = float(np.mean(cur.haze_mask[y0:y1, x0:x1]))
        snow_frac = float(np.mean(cur.snow_mask[y0:y1, x0:x1]))

        # Morphological opening removes 1-2 px edge jitter while keeping >=10px roads & buildings
        cell_raw = raw_change[y0:y1, x0:x1]
        cleaned = binary_opening(cell_raw, structure=np.ones((3, 3)))
        # Bridge tiny diagonal breaks on narrow roads
        cleaned = binary_dilation(cleaned, structure=np.ones((3, 3)))

        lbl = label(cleaned)
        regions = [reg for reg in regionprops(lbl) if reg.area >= config.min_blob_area_px]

        # Embedding cosine distance over the cell (reflectance scaled back to 0..10000)
        ref_cell_u16 = (ref.array_norm[:, y0:y1, x0:x1] * 10000.0).astype(np.float32)
        cur_cell_u16 = (cur.array_norm[:, y0:y1, x0:x1] * 10000.0).astype(np.float32)
        e_ref = embedder.embed_tile(ref_cell_u16)
        e_cur = embedder.embed_tile(cur_cell_u16)
        emb_dist = float(np.clip(1.0 - float(np.dot(e_ref, e_cur)), 0.0, 2.0))

        # Vegetation-only ratio over valid pixels in cell
        mean_struct = float(np.mean(struct_mag[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
        mean_veg = float(np.mean(veg_delta_mag[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
        veg_only_ratio = float(mean_veg / (mean_struct + mean_veg + 1e-5))

        if regions:
            # Select dominant coherent change region (or union of significant regions)
            keep_mask = np.zeros_like(cleaned, dtype=bool)
            for reg in regions:
                keep_mask |= lbl == reg.label
            main_reg = max(regions, key=lambda r_prop: r_prop.area)
            by0, bx0, by1, bx1 = main_reg.bbox
            # Union bbox across kept regions
            ys, xs = np.where(keep_mask)
            local_bbox = (
                int(x0 + int(xs.min())),
                int(y0 + int(ys.min())),
                int(x0 + int(xs.max()) + 1),
                int(y0 + int(ys.max()) + 1),
            )
            blob_area = int(np.count_nonzero(keep_mask))

            bw = max(1, bx1 - bx0)
            bh = max(1, by1 - by0)
            aspect_ratio = float(max(bw, bh) / min(bw, bh))
            perim = float(max(1.0, main_reg.perimeter))
            perim_complexity = float((perim * perim) / (4.0 * np.pi * max(1.0, float(main_reg.area))))

            mean_d_ndvi = float(np.mean(d_ndvi[y0:y1, x0:x1][keep_mask]))
            mean_d_ndwi = float(np.mean(d_ndwi[y0:y1, x0:x1][keep_mask]))
            mean_d_bright = float(np.mean(d_bright[y0:y1, x0:x1][keep_mask]))
            mean_d_built = float(np.mean(d_built[y0:y1, x0:x1][keep_mask]))
            mean_d_red = float(np.mean(d_r[y0:y1, x0:x1][keep_mask]))
            mean_d_nir = float(np.mean(d_nir[y0:y1, x0:x1][keep_mask]))
            before_ndvi = float(np.mean(ref_idx_map.ndvi[y0:y1, x0:x1][keep_mask]))
            after_bright = float(np.mean(cur_idx_map.brightness[y0:y1, x0:x1][keep_mask]))
            after_ndvi = float(np.mean(cur_idx_map.ndvi[y0:y1, x0:x1][keep_mask]))

            area_frac = min(1.0, float(blob_area) / (CELL_SIZE_PX * CELL_SIZE_PX * 0.06))
            index_strength = float(
                np.clip(
                    0.40 * min(1.0, abs(mean_d_built) * 4.5)
                    + 0.30 * min(1.0, abs(mean_d_ndwi) * 2.5)
                    + 0.30 * min(1.0, abs(mean_d_ndvi) * 2.0)
                    + 0.35 * min(1.0, abs(mean_d_bright) * 6.5),
                    0.0,
                    1.0,
                )
            )
            fused_score = float(
                np.clip(0.60 * index_strength + 0.25 * area_frac + 0.15 * min(1.0, emb_dist * 3.5), 0.0, 1.0)
            )
        else:
            keep_mask = np.zeros_like(cleaned, dtype=bool)
            local_bbox = None
            blob_area = 0
            aspect_ratio = 1.0
            perim_complexity = 1.0
            mean_d_ndvi = float(np.mean(d_ndvi[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            mean_d_ndwi = float(np.mean(d_ndwi[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            mean_d_bright = float(np.mean(d_bright[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            mean_d_built = float(np.mean(d_built[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            mean_d_red = float(np.mean(d_r[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            mean_d_nir = float(np.mean(d_nir[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            before_ndvi = float(np.mean(ref_idx_map.ndvi[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            after_bright = float(np.mean(cur_idx_map.brightness[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            after_ndvi = float(np.mean(cur_idx_map.ndvi[y0:y1, x0:x1][cell_valid])) if np.any(cell_valid) else 0.0
            fused_score = float(np.clip(0.5 * mean_struct + 0.2 * min(1.0, emb_dist), 0.0, 0.35))

        out[cell_id] = CellObservation(
            scene_idx=scene_idx,
            scene_id=cur.scene_id,
            captured_at=cur.captured_at,
            sensor=cur.sensor,
            cell_id=cell_id,
            valid_fraction=round(valid_frac, 4),
            cloud_fraction=round(cloud_frac, 4),
            shadow_fraction=round(shadow_frac, 4),
            haze_fraction=round(haze_frac, 4),
            snow_fraction=round(snow_frac, 4),
            residual_shift_px=cur.residual_shift_px,
            change_mask=keep_mask,
            blob_area_px=blob_area,
            local_bbox=local_bbox,
            fused_score=round(fused_score, 4),
            embedding_dist=round(emb_dist, 4),
            mean_d_ndvi=round(mean_d_ndvi, 4),
            mean_d_ndwi=round(mean_d_ndwi, 4),
            mean_d_bright=round(mean_d_bright, 4),
            mean_d_built=round(mean_d_built, 4),
            mean_d_red=round(mean_d_red, 4),
            mean_d_nir=round(mean_d_nir, 4),
            before_mean_ndvi=round(before_ndvi, 4),
            after_mean_bright=round(after_bright, 4),
            after_mean_ndvi=round(after_ndvi, 4),
            aspect_ratio=round(aspect_ratio, 3),
            perimeter_complexity=round(perim_complexity, 3),
            vegetation_only_ratio=round(veg_only_ratio, 4),
        )

    return out
