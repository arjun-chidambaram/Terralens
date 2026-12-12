"""Co-registration, radiometric normalization, and quality masks for TerraLens."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

import numpy as np
from scipy import fft as scipy_fft
from scipy.ndimage import binary_dilation, gaussian_filter, shift as ndi_shift
from skimage.exposure import match_histograms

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


def _masked_cross_correlation_shift(
    fixed: np.ndarray,
    moving: np.ndarray,
    fixed_mask: np.ndarray,
    moving_mask: np.ndarray,
    overlap_ratio: float = 0.3,
) -> tuple[float, float]:
    """Float32 FFT masked normalized cross-correlation (memory-lean sequential buffers)."""
    h, w = fixed.shape
    if h >= 640 and w >= 640:
        cy0 = (h - 512) // 2
        cx0 = (w - 512) // 2
        fm_c = fixed_mask[cy0 : cy0 + 512, cx0 : cx0 + 512]
        mm_c = moving_mask[cy0 : cy0 + 512, cx0 : cx0 + 512]
        if float(np.mean(fm_c)) >= 0.35 and float(np.mean(mm_c)) >= 0.35:
            fixed = fixed[cy0 : cy0 + 512, cx0 : cx0 + 512]
            moving = moving[cy0 : cy0 + 512, cx0 : cx0 + 512]
            fixed_mask = fm_c
            moving_mask = mm_c
            h, w = 512, 512

    out_h, out_w = 2 * h - 1, 2 * w - 1
    fft_shape = (scipy_fft.next_fast_len(out_h), scipy_fft.next_fast_len(out_w))

    fm = fixed_mask.astype(np.float32)
    mm_rev = moving_mask.astype(np.float32)[::-1, ::-1]
    ff_m = scipy_fft.rfft2(fm, s=fft_shape, workers=1)
    mm_m = scipy_fft.rfft2(mm_rev, s=fft_shape, workers=1)
    del fm, mm_rev

    overlap = scipy_fft.irfft2(ff_m * mm_m, s=fft_shape, workers=1)[:out_h, :out_w]
    safe_overlap = np.maximum(overlap, 1e-6)

    # Fixed image moments using mm_m, then release f0 and mm_m before loading moving moments
    f0 = np.where(fixed_mask, fixed, 0.0).astype(np.float32)
    ff_0 = scipy_fft.rfft2(f0, s=fft_shape, workers=1)
    mean1 = scipy_fft.irfft2(ff_0 * mm_m, s=fft_shape, workers=1)[:out_h, :out_w]
    f2_fft = scipy_fft.rfft2(f0 * f0, s=fft_shape, workers=1)
    del f0
    var1 = scipy_fft.irfft2(f2_fft * mm_m, s=fft_shape, workers=1)[:out_h, :out_w] - (mean1 * mean1) / safe_overlap
    del f2_fft, mm_m

    # Cross-correlation and moving image moments
    m0_rev = np.where(moving_mask, moving, 0.0).astype(np.float32)[::-1, ::-1]
    mm_0 = scipy_fft.rfft2(m0_rev, s=fft_shape, workers=1)
    xcorr = scipy_fft.irfft2(ff_0 * mm_0, s=fft_shape, workers=1)[:out_h, :out_w]
    del ff_0
    mean2 = scipy_fft.irfft2(ff_m * mm_0, s=fft_shape, workers=1)[:out_h, :out_w]
    del mm_0
    m2_fft = scipy_fft.rfft2(m0_rev * m0_rev, s=fft_shape, workers=1)
    del m0_rev
    var2 = scipy_fft.irfft2(ff_m * m2_fft, s=fft_shape, workers=1)[:out_h, :out_w] - (mean2 * mean2) / safe_overlap
    del m2_fft, ff_m

    num = xcorr - (mean1 * mean2) / safe_overlap
    del xcorr, mean1, mean2, safe_overlap
    denom = np.sqrt(np.maximum(var1, 0.0) * np.maximum(var2, 0.0))
    del var1, var2

    max_ov = float(overlap.max()) if overlap.size else 0.0
    valid = (denom > 1e-6) & (overlap >= overlap_ratio * max_ov)
    del overlap
    ncc = np.where(valid, num / np.maximum(denom, 1e-6), -2.0)
    del valid, num, denom
    iy, ix = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    del ncc
    return float(iy - (h - 1)), float(ix - (w - 1))


def preprocess_scenes(
    scenes: list[SceneData] | list[Callable[[], SceneData]],
    config: ChangeAnalysisConfig,
    *,
    progress_callback: Callable[[int, str, str], None] | None = None,
    release_inputs: bool = False,
) -> list[ScenePreprocessed]:
    """Run co-registration, radiometric normalization, and quality masking."""
    if not scenes:
        return []

    first_item = scenes[0]
    if callable(first_item):
        loaders: list[Callable[[], SceneData]] = scenes  # type: ignore[assignment]
        ordered_items: list[Any] = loaders
        is_lazy = True
    else:
        ordered_items = sorted(scenes, key=lambda s: _parse_dt(s.captured_at))  # type: ignore[arg-type]
        is_lazy = False

    ordered_count = len(ordered_items)
    ref_01: np.ndarray | None = None
    ref_lum: np.ndarray | None = None
    ref_clear_init: np.ndarray | None = None
    ref_sensor = ""

    results: list[ScenePreprocessed] = []

    for idx, item in enumerate(ordered_items):
        scene: SceneData = item() if is_lazy else item
        arr_01 = np.clip(scene.array[:4].astype(np.float32) / 10000.0, 0.0, 1.0)
        if release_inputs or is_lazy:
            object.__setattr__(scene, "array", np.empty((0, 0, 0), dtype=np.uint16))

        if idx == 0:
            ref_01 = arr_01.copy()
            ref_lum = ref_01[:3].mean(axis=0)
            ref_clear_init = ~_initial_bright_mask(ref_01)
            ref_sensor = scene.sensor

        assert ref_01 is not None and ref_lum is not None and ref_clear_init is not None
        mov_lum = arr_01[:3].mean(axis=0)
        mov_clear_init = ~_initial_bright_mask(arr_01)

        if progress_callback is not None:
            pct = 8 + int((idx / max(1, ordered_count)) * 14)
            progress_callback(
                pct,
                "co_registration",
                f"Co-registering {scene.scene_id} ({idx + 1}/{ordered_count})",
            )

        # 1. Co-registration (float32 masked FFT cross-correlation)
        shift_applied = (0.0, 0.0)
        if idx > 0:
            dy, dx = _masked_cross_correlation_shift(
                ref_lum,
                mov_lum,
                ref_clear_init,
                mov_clear_init,
            )
            if config.enable_registration and (abs(dy) <= 12.0 and abs(dx) <= 12.0):
                for b in range(4):
                    arr_01[b] = np.clip(
                        ndi_shift(arr_01[b], shift=(dy, dx), order=1, mode="nearest"),
                        0.0,
                        1.0,
                    )
                shift_applied = (round(dy, 3), round(dx, 3))
                aligned_lum = arr_01[:3].mean(axis=0)
                aligned_clear = ~_initial_bright_mask(arr_01)
                res_dy, res_dx = _masked_cross_correlation_shift(
                    ref_lum,
                    aligned_lum,
                    ref_clear_init,
                    aligned_clear,
                )
                residual_px = float(np.hypot(res_dy, res_dx))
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
        if config.enable_normalization and idx > 0 and scene.sensor != ref_sensor:
            for b in range(4):
                arr_01[b] = _match_band_clear_pixels(
                    arr_01[b], ref_01[b], mov_clear_post, ref_clear_init
                )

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
            # Separable 1D dilations equal np.ones((75, 75)) at ~37x lower cost
            near_cloud = binary_dilation(
                binary_dilation(cloud_mask, structure=np.ones((75, 1), dtype=bool)),
                structure=np.ones((1, 75), dtype=bool),
            )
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
        gc.collect()

    return results
