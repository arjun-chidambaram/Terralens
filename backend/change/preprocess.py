"""Co-registration, radiometric normalization, and quality masks for TerraLens."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, shift as ndi_shift
from skimage.exposure import match_histograms
from skimage.registration import phase_cross_correlation

from backend.change.config import ChangeAnalysisConfig
from backend.ingest.reader import SceneData


@dataclass
class ScenePreprocessed:
    scene_id: str
    sensor: str
    captured_at: str
    dt: datetime
    crs: str
    transform: Any
    width: int
    height: int
    array_norm: np.ndarray  # shape: (4, H, W), float32 in ~[0.0, 1.0]
    shift_applied: tuple[float, float]
    residual_shift_px: float
    cloud_mask: np.ndarray
    shadow_mask: np.ndarray
    haze_mask: np.ndarray
    snow_mask: np.ndarray
    valid_mask: np.ndarray


def _parse_dt(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _initial_bright_mask(arr_01: np.ndarray) -> np.ndarray:
    r, g, b, nir = arr_01[0], arr_01[1], arr_01[2], arr_01[3]
    return (r > 0.58) & (g > 0.58) & (b > 0.58) & (nir > 0.54)


def _match_band_clear_pixels(
    src_band: np.ndarray,
    ref_band: np.ndarray,
    src_clear: np.ndarray,
    ref_clear: np.ndarray,
) -> np.ndarray:
    """Match src_band histogram to ref_band using clear pixels, preserving outlier tails."""
    src_vals = src_band[src_clear]
    ref_vals = ref_band[ref_clear]
    if src_vals.size < 256 or ref_vals.size < 256:
        return src_band.copy()

    matched_vals = match_histograms(src_vals, ref_vals)
    # Build monotone lookup via sorted quantiles
    order = np.argsort(src_vals)
    xs = src_vals[order]
    ys = np.sort(matched_vals)

    # Anchor dark-to-mid quantiles [0%, 92%] so dark land cover (water/forest/road) matches
    # exactly while bright new construction or clouds/snow above clear range extrapolate via gain.
    n = xs.size
    lo_idx = 0
    hi_idx = min(n - 1, int(0.92 * n))
    xs_core = xs[lo_idx : hi_idx + 1]
    ys_core = ys[lo_idx : hi_idx + 1]
    if xs_core.size < 32 or float(xs_core[-1] - xs_core[0]) < 1e-4:
        xs_core = xs
        ys_core = ys

    # Subsample to 2048 points for fast, smooth monotonic interpolation
    step = max(1, xs_core.size // 2048)
    xs_sub = xs_core[::step]
    ys_sub = ys_core[::step]
    if xs_sub[-1] < xs_core[-1]:
        xs_sub = np.append(xs_sub, xs_core[-1])
        ys_sub = np.append(ys_sub, ys_core[-1])

    q10 = min(xs_core.size - 1, int(0.10 * xs_core.size))
    q90 = min(xs_core.size - 1, int(0.90 * xs_core.size))
    span_x = float(xs_core[q90] - xs_core[q10])
    span_y = float(ys_core[q90] - ys_core[q10])
    slope = float(np.clip(span_y / max(1e-4, span_x), 0.80, 1.25))

    out = np.interp(src_band, xs_sub, ys_sub).astype(np.float32)
    high_tail = src_band > xs_sub[-1]
    if np.any(high_tail):
        out[high_tail] = ys_sub[-1] + (src_band[high_tail] - xs_sub[-1]) * slope
    return np.clip(out, 0.0, 1.0)


def preprocess_scenes(
    scenes: list[SceneData],
    config: ChangeAnalysisConfig,
    *,
    progress_callback: Callable[[int, str, str], None] | None = None,
) -> list[ScenePreprocessed]:
    """Run co-registration, radiometric normalization, and quality masking."""
    if not scenes:
        return []

    ordered = sorted(scenes, key=lambda s: _parse_dt(s.captured_at))
    ordered_count = len(ordered)
    ref_scene = ordered[0]
    ref_01 = np.clip(ref_scene.array[:4].astype(np.float32) / 10000.0, 0.0, 1.0)
    ref_lum = ref_01[:3].mean(axis=0)
    ref_clear_init = ~_initial_bright_mask(ref_01)

    results: list[ScenePreprocessed] = []

    for idx, scene in enumerate(ordered):
        arr_01 = np.clip(scene.array[:4].astype(np.float32) / 10000.0, 0.0, 1.0)
        mov_lum = arr_01[:3].mean(axis=0)
        mov_clear_init = ~_initial_bright_mask(arr_01)

        if progress_callback is not None:
            pct = 8 + int((idx / max(1, ordered_count)) * 14)
            progress_callback(
                pct,
                "co_registration",
                f"Co-registering {scene.scene_id} ({idx + 1}/{ordered_count})",
            )

        # 1. Co-registration (phase cross-correlation)
        shift_applied = (0.0, 0.0)
        if idx > 0:
            detected_shift, _, _ = phase_cross_correlation(
                ref_lum,
                mov_lum,
                upsample_factor=10,
                reference_mask=ref_clear_init,
                moving_mask=mov_clear_init,
                normalization="phase",
            )
            dy, dx = float(detected_shift[0]), float(detected_shift[1])
            if config.enable_registration and (abs(dy) <= 12.0 and abs(dx) <= 12.0):
                shifted = np.zeros_like(arr_01)
                for b in range(4):
                    shifted[b] = ndi_shift(arr_01[b], shift=(dy, dx), order=1, mode="nearest")
                arr_01 = np.clip(shifted, 0.0, 1.0)
                shift_applied = (round(dy, 3), round(dx, 3))
                aligned_lum = arr_01[:3].mean(axis=0)
                aligned_clear = ~_initial_bright_mask(arr_01)
                res_shift, _, _ = phase_cross_correlation(
                    ref_lum,
                    aligned_lum,
                    upsample_factor=10,
                    reference_mask=ref_clear_init,
                    moving_mask=aligned_clear,
                    normalization="phase",
                )
                residual_px = float(np.hypot(res_shift[0], res_shift[1]))
            else:
                residual_px = float(np.hypot(dy, dx))
        else:
            residual_px = 0.0

        # 2. Radiometric normalization per sensor (histogram matching on clear pixels)
        if progress_callback is not None:
            pct = 22 + int((idx / max(1, ordered_count)) * 12)
            progress_callback(
                pct,
                "normalisation",
                f"Normalising radiometry for {scene.scene_id} ({idx + 1}/{ordered_count})",
            )
        mov_clear_post = ~_initial_bright_mask(arr_01)
        if config.enable_normalization and idx > 0 and scene.sensor != ref_scene.sensor:
            norm_arr = np.zeros_like(arr_01)
            for b in range(4):
                norm_arr[b] = _match_band_clear_pixels(
                    arr_01[b], ref_01[b], mov_clear_post, ref_clear_init
                )
            arr_01 = norm_arr

        # 3. Quality masks (cloud, shadow, snow-like bright patch, haze)
        if progress_callback is not None:
            pct = 34 + int((idx / max(1, ordered_count)) * 12)
            progress_callback(
                pct,
                "masks",
                f"Computing quality masks for {scene.scene_id} ({idx + 1}/{ordered_count})",
            )
        h, w = scene.height, scene.width
        if config.enable_quality_masks:
            r, g, b, nir = arr_01[0], arr_01[1], arr_01[2], arr_01[3]
            lum = (r + g + b) / 3.0

            # Snow-like bright patch: elevated blue relative to red, bright visible+NIR
            snow_raw = (b > 0.62) & (g > 0.60) & (r > 0.55) & ((b - r) > 0.045) & (nir < 0.78)
            snow_mask = binary_dilation(snow_raw, structure=np.ones((5, 5)))

            # Cloud mask: bright neutral high reflectance across RGB & NIR (not snow-tinted)
            cloud_raw = (r > 0.58) & (g > 0.58) & (b > 0.58) & (nir > 0.54) & ~snow_raw
            cloud_mask = binary_dilation(cloud_raw, structure=np.ones((9, 9))) & ~snow_mask

            # Cloud shadow mask: abnormal darkening near a bright cloud that is NOT water (NDWI < 0.15)
            ndwi_cur = (g - nir) / (g + nir + 1e-4)
            near_cloud = binary_dilation(cloud_mask, structure=np.ones((75, 75)))
            shadow_raw = near_cloud & (lum < 0.165) & ((ref_lum - lum) > 0.045) & (ndwi_cur < 0.15) & ~cloud_mask & ~snow_mask
            shadow_mask = binary_dilation(shadow_raw, structure=np.ones((9, 9))) & (ndwi_cur < 0.15)

            # Regional haze detection + smooth additive veil attenuation
            blue_excess = gaussian_filter(b - ref_01[2], sigma=28.0, mode="reflect")
            red_excess = gaussian_filter(r - ref_01[0], sigma=28.0, mode="reflect")
            haze_mask = (
                (blue_excess > 0.025)
                & (red_excess > 0.015)
                & ~cloud_mask
                & ~snow_mask
            )
            if idx > 0 and np.any(haze_mask):
                # Subtract smooth low-frequency veil on hazy regions so underlying surfaces stay readable
                veil_mask_f = gaussian_filter(haze_mask.astype(np.float32), sigma=12.0)
                for band_idx in range(3):
                    veil = np.maximum(
                        0.0,
                        gaussian_filter(arr_01[band_idx] - ref_01[band_idx], sigma=40.0),
                    )
                    arr_01[band_idx] = np.clip(
                        arr_01[band_idx] - veil_mask_f * veil * 0.85, 0.0, 1.0
                    )

            valid_mask = ~(cloud_mask | shadow_mask | snow_mask)
        else:
            cloud_mask = np.zeros((h, w), dtype=bool)
            shadow_mask = np.zeros((h, w), dtype=bool)
            haze_mask = np.zeros((h, w), dtype=bool)
            snow_mask = np.zeros((h, w), dtype=bool)
            valid_mask = np.ones((h, w), dtype=bool)

        results.append(
            ScenePreprocessed(
                scene_id=scene.scene_id,
                sensor=scene.sensor,
                captured_at=scene.captured_at,
                dt=_parse_dt(scene.captured_at),
                crs=scene.crs,
                transform=scene.transform,
                width=w,
                height=h,
                array_norm=arr_01,
                shift_applied=shift_applied,
                residual_shift_px=round(residual_px, 4),
                cloud_mask=cloud_mask,
                shadow_mask=shadow_mask,
                haze_mask=haze_mask,
                snow_mask=snow_mask,
                valid_mask=valid_mask,
            )
        )

    return results
