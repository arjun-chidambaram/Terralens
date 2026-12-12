"""Seasonal suppression, temporal persistence, classification, and confidence scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from backend.change.config import ChangeAnalysisConfig
from backend.change.evidence import (
    CELL_SIZE_PX,
    GRID_N,
    CellObservation,
    SpectralIndices,
    compute_indices,
    compute_pair_evidence,
)
from backend.change.preprocess import ScenePreprocessed
from backend.ingest.embedder import EmbedderProtocol


@dataclass
class DetectedCandidate:
    candidate_id: str
    cell_id: str
    scene_before_id: str
    scene_after_id: str
    before_idx: int
    first_visible_idx: int
    before_date: str
    after_date: str
    change_type: str
    change_score: float
    confidence: float
    status: str  # "pending" or "suppressed"
    suppression_reason: str | None
    residual_shift_px: float
    pixel_bbox: tuple[int, int, int, int]
    geo_bbox: list[float]
    change_mask: np.ndarray  # (256, 256) bool in cell space
    explanation: dict[str, Any]


def _cell_geo_bbox(transform: Any, px_bbox: tuple[int, int, int, int]) -> list[float]:
    x0, y0, x1, y1 = px_bbox
    west = float(transform.c + x0 * transform.a)
    east = float(transform.c + x1 * transform.a)
    north = float(transform.f + y0 * transform.e)
    south = float(transform.f + y1 * transform.e)
    return [min(west, east), min(south, north), max(west, east), max(south, north)]


def _same_season_indices(
    scenes: list[ScenePreprocessed], target_idx: int
) -> list[int]:
    target_dt = scenes[target_idx].dt
    target_doy = target_dt.timetuple().tm_yday
    matches: list[int] = []
    for i, sc in enumerate(scenes):
        if i == target_idx or sc.dt.year == target_dt.year:
            continue
        doy = sc.dt.timetuple().tm_yday
        diff = min(abs(target_doy - doy), 365 - abs(target_doy - doy))
        if diff <= 45:
            matches.append(i)
    return matches


SUPPRESSION_PRIORITY: tuple[str, ...] = (
    "cloud/shadow",
    "haze",
    "snow_like_bright_patch",
    "registration",
    "sensor",
    "seasonal",
    "insufficient_persistence",
)


def _resolve_suppression_reasons(flags: dict[str, bool], *, fallback_if_empty: bool = True) -> list[str]:
    """Return matching suppression reasons in dominant-confounder priority order."""
    matched = [reason for reason in SUPPRESSION_PRIORITY if flags.get(reason, False)]
    if not matched and fallback_if_empty:
        return ["below_threshold"]
    return matched


def _classify_change(obs: CellObservation) -> str:
    # Water extent variation: clear NDWI shift with dark water, darkening, or small brightness change
    if abs(obs.mean_d_ndwi) >= 0.20 and (
        (obs.after_mean_bright < 0.12 and obs.mean_d_bright <= 0.04)
        or obs.mean_d_bright <= -0.05
        or (
            abs(obs.mean_d_bright) <= 0.05
            and obs.after_mean_bright < 0.22
            and obs.before_mean_ndvi < 0.35
        )
    ):
        return "water_extent_variation"

    # Road development: elongated linear geometry with asphalt-like darkening/neutral brightness
    if (obs.aspect_ratio >= 2.3 or obs.perimeter_complexity >= 3.0) and 0.11 <= obs.after_mean_bright < 0.24:
        return "road_development"

    # Forest clearance: high initial forest NDVI dropping sharply to bare soil
    if obs.before_mean_ndvi >= 0.42 and obs.mean_d_ndvi <= -0.28 and obs.mean_d_red >= 0.09:
        if obs.after_mean_bright < 0.31 and obs.mean_d_bright >= 0.05:
            return "clearance"

    # Construction: strong built-up increase + elevated visible brightness
    if obs.mean_d_built >= 0.08 and obs.mean_d_bright >= 0.01:
        return "construction"

    if obs.mean_d_ndvi <= -0.22 and obs.before_mean_ndvi >= 0.35:
        return "clearance"

    return "other"


def _iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.count_nonzero(mask_a & mask_b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(mask_a | mask_b))
    return float(inter) / float(max(1, union))


def analyze_timeseries(
    scenes: list[ScenePreprocessed],
    embedder: EmbedderProtocol,
    config: ChangeAnalysisConfig,
    *,
    cells_filter: list[tuple[int, int]] | None = None,
    progress_callback: Callable[[int, str, str], None] | None = None,
) -> list[DetectedCandidate]:
    """Run multi-temporal change analysis across preprocessed scenes."""
    if len(scenes) < 2:
        return []

    if progress_callback is not None:
        progress_callback(48, "evidence", "Computing spectral indices & embeddings")
    indices_per_scene: list[SpectralIndices] = [
        compute_indices(sc.array_norm) for sc in scenes
    ]
    ref_scene = scenes[0]
    ref_idx_map = indices_per_scene[0]

    # Precompute per-scene, per-cell observations vs baseline scene 0
    obs_matrix: dict[str, list[CellObservation]] = {}
    cells_list = (
        cells_filter
        if cells_filter is not None
        else [(r, c) for r in range(GRID_N) for c in range(GRID_N)]
    )
    for r, c in cells_list:
        obs_matrix[f"r{r}c{c}"] = []

    total_pairs = max(1, len(scenes) - 1)
    for t_idx in range(1, len(scenes)):
        if progress_callback is not None:
            pct = 50 + int(((t_idx - 1) / total_pairs) * 28)
            progress_callback(
                pct,
                "evidence",
                f"Evaluating change evidence ({scenes[t_idx].scene_id}, {t_idx}/{total_pairs})",
            )
        pair_obs = compute_pair_evidence(
            ref_scene,
            scenes[t_idx],
            ref_idx_map,
            indices_per_scene[t_idx],
            embedder,
            config,
            scene_idx=t_idx,
            cells_filter=cells_list,
        )
        for cid, obs in pair_obs.items():
            obs_matrix[cid].append(obs)

    if progress_callback is not None:
        progress_callback(80, "persistence", "Checking seasonal cycles & temporal persistence")

    # Archive-wide typical seasonal NDVI delta per time step (for seasonal fallback)
    archive_seasonal_ndvi = []
    for t_idx in range(1, len(scenes)):
        veg_deltas = [
            abs(obs.mean_d_ndvi)
            for cid_obs in obs_matrix.values()
            for obs in cid_obs
            if obs.scene_idx == t_idx and obs.blob_area_px == 0
        ]
        archive_seasonal_ndvi.append(float(np.median(veg_deltas)) if veg_deltas else 0.0)

    candidates: list[DetectedCandidate] = []
    cand_counter = 1

    for r, c in cells_list:
        cell_id = f"r{r}c{c}"
        cell_px_bbox = (
            c * CELL_SIZE_PX,
            r * CELL_SIZE_PX,
            (c + 1) * CELL_SIZE_PX,
            (r + 1) * CELL_SIZE_PX,
        )
        timeline = obs_matrix[cell_id]
        # Track confounders observed in this cell for explanations / suppressed entries
        cell_confounders: list[str] = []
        max_cloud_seen = max((o.cloud_fraction for o in timeline), default=0.0)
        max_shadow_seen = max((o.shadow_fraction for o in timeline), default=0.0)
        max_haze_seen = max((o.haze_fraction for o in timeline), default=0.0)
        max_snow_seen = max((o.snow_fraction for o in timeline), default=0.0)
        max_shift_seen = max((o.residual_shift_px for o in timeline), default=0.0)

        if max_cloud_seen > 0.05:
            cell_confounders.append(f"cloud {int(round(max_cloud_seen * 100))}% masked")
        if max_shadow_seen > 0.05:
            cell_confounders.append(f"shadow {int(round(max_shadow_seen * 100))}% masked")
        if max_haze_seen > 0.10:
            cell_confounders.append("haze veil attenuated")
        if max_snow_seen > 0.03:
            cell_confounders.append("snow-like bright patch masked")
        if config.enable_registration and any(s.shift_applied != (0.0, 0.0) for s in scenes):
            cell_confounders.append("registration shift corrected")
        if config.enable_normalization:
            cell_confounders.append("sensor histogram matched")

        # Identify observations with coherent spatial change blobs
        active_obs = [
            o
            for o in timeline
            if o.blob_area_px >= config.min_blob_area_px
            and (not config.enable_quality_masks or o.valid_fraction >= config.min_valid_cell_fraction)
        ]

        if not active_obs:
            # No coherent structural change survived quality masks: record suppressed confounder if significant
            max_cloud_shadow_sum = max(
                (o.cloud_fraction + o.shadow_fraction for o in timeline), default=0.0
            )
            matching_reasons = _resolve_suppression_reasons(
                {
                    "cloud/shadow": (
                        max_cloud_seen >= 0.10
                        or max_shadow_seen >= 0.08
                        or max_cloud_shadow_sum >= 0.10
                    ),
                    "haze": max_haze_seen >= 0.20,
                    "snow_like_bright_patch": max_snow_seen >= 0.04,
                    "registration": (not config.enable_registration and max_shift_seen > 0.8)
                    or max_shift_seen > 0.8,
                    "sensor": (
                        not config.enable_normalization
                        and any(o.sensor != ref_scene.sensor for o in timeline)
                    ),
                    "seasonal": any(abs(o.mean_d_ndvi) >= 0.04 for o in timeline),
                    "insufficient_persistence": False,
                },
                fallback_if_empty=False,
            )

            if matching_reasons:
                suppressed_reason = matching_reasons[0]
                type_map = {
                    "cloud/shadow": "cloud_and_shadow",
                    "haze": "haze",
                    "snow_like_bright_patch": "snow_like_bright_patch",
                    "registration": "registration_shift",
                    "sensor": "sensor_difference",
                    "seasonal": "seasonal_vegetation",
                }
                suppressed_type = type_map.get(suppressed_reason, "no_change")
                worst_obs = max(timeline, key=lambda o: o.fused_score)
                candidates.append(
                    DetectedCandidate(
                        candidate_id=f"cand_{cand_counter:03d}",
                        cell_id=cell_id,
                        scene_before_id=ref_scene.scene_id,
                        scene_after_id=worst_obs.scene_id,
                        before_idx=0,
                        first_visible_idx=worst_obs.scene_idx,
                        before_date=ref_scene.captured_at,
                        after_date=worst_obs.captured_at,
                        change_type=suppressed_type,
                        change_score=worst_obs.fused_score,
                        confidence=round(min(0.35, worst_obs.fused_score * 0.5), 4),
                        status="suppressed",
                        suppression_reason=suppressed_reason,
                        residual_shift_px=worst_obs.residual_shift_px,
                        pixel_bbox=cell_px_bbox,
                        geo_bbox=_cell_geo_bbox(ref_scene.transform, cell_px_bbox),
                        change_mask=np.zeros((CELL_SIZE_PX, CELL_SIZE_PX), dtype=bool),
                        explanation={
                            "signals_used": ["ndvi_delta", "ndwi_delta", "brightness_delta", "built_up_delta", "embedding_distance"],
                            "confounders_suppressed": cell_confounders,
                            "processing_steps": _steps_list(config),
                            "suppression_reason": suppressed_reason,
                            "matching_suppression_reasons": matching_reasons,
                            "last_clear_before_date": ref_scene.captured_at,
                            "first_visible_date": worst_obs.captured_at,
                            "supporting_later_observations": 0,
                            "residual_shift_px": worst_obs.residual_shift_px,
                        },
                    )
                )
                cand_counter += 1
            continue

        # Pick the earliest observation that has persistent spatial support (>= min_later_observations),
        # so a transient cloud-fringe/snow artifact at an earlier step does not mask a later real onset.
        first_obs = active_obs[0]
        supporting_obs: list[CellObservation] = []
        for cand_obs in active_obs:
            later = [
                o
                for o in timeline
                if o.scene_idx > cand_obs.scene_idx
                and (not config.enable_quality_masks or o.valid_fraction >= config.min_valid_cell_fraction)
            ]
            supp = [
                o
                for o in later
                if o.blob_area_px >= config.min_blob_area_px
                and _iou(cand_obs.change_mask, o.change_mask) >= 0.25
            ]
            if not config.enable_persistence or len(supp) >= config.min_later_observations:
                first_obs = cand_obs
                supporting_obs = supp
                break
        else:
            # None met persistence: report the earliest/strongest candidate as suppressed
            later_fallback = [
                o
                for o in timeline
                if o.scene_idx > first_obs.scene_idx
                and (not config.enable_quality_masks or o.valid_fraction >= config.min_valid_cell_fraction)
            ]
            supporting_obs = [
                o
                for o in later_fallback
                if o.blob_area_px >= config.min_blob_area_px
                and _iou(first_obs.change_mask, o.change_mask) >= 0.25
            ]

        first_visible_idx = first_obs.scene_idx

        # Last clear "before" observation prior to first_visible_idx
        before_idx = 0
        for prev_obs in reversed(timeline):
            if prev_obs.scene_idx < first_visible_idx:
                if (
                    prev_obs.valid_fraction >= max(0.85, config.min_valid_cell_fraction)
                    and prev_obs.cloud_fraction <= 0.10
                    and prev_obs.shadow_fraction <= 0.10
                    and prev_obs.blob_area_px < config.min_blob_area_px
                ):
                    before_idx = prev_obs.scene_idx
                    break
        before_scene = scenes[before_idx]

        # Representative observation: prefer cleanest cloud/shadow-free persistent frame
        supported_pool = [first_obs, *supporting_obs]
        clean_pool = [
            o for o in supported_pool if o.cloud_fraction <= 0.01 and o.shadow_fraction <= 0.01
        ]
        pick_pool = clean_pool or supported_pool
        rep_obs = max(
            pick_pool,
            key=lambda o: (round(o.valid_fraction, 2), o.fused_score),
        )

        # Step 5: Seasonal suppression check (same-season cross-year comparison)
        same_season_idxs = _same_season_indices(scenes, rep_obs.scene_idx)
        seasonal_similarity = 0.0
        is_seasonal_only = False
        if config.enable_seasonal_suppression:
            # Check if same-season observation exists in another year and matches current state
            if rep_obs.vegetation_only_ratio > 0.72 and abs(rep_obs.mean_d_built) < 0.08:
                is_seasonal_only = True
            for s_idx in same_season_idxs:
                if s_idx == 0:
                    # Baseline itself is same season: compare rep_obs vs baseline directly
                    if rep_obs.fused_score < 0.22:
                        seasonal_similarity = max(seasonal_similarity, 0.8)
                else:
                    # Compare same-season pair delta
                    s_obs = next((o for o in timeline if o.scene_idx == s_idx), None)
                    if s_obs is not None and s_obs.blob_area_px > 0 and rep_obs.blob_area_px > 0:
                        # If both years show identical seasonal greenness without structural diff
                        if rep_obs.vegetation_only_ratio > 0.65:
                            seasonal_similarity = max(seasonal_similarity, 0.75)

        reg_suppressed = (
            not config.enable_registration
            and rep_obs.residual_shift_px > 0.8
            and rep_obs.blob_area_px < 1500
        )
        persistence_suppressed = (
            config.enable_persistence and len(supporting_obs) < config.min_later_observations
        )

        # Compute confidence from change score, valid pixel fraction, registration residual,
        # seasonal similarity, and signal agreement
        valid_factor = float(np.clip(rep_obs.valid_fraction, 0.0, 1.0))
        reg_penalty = float(np.clip(1.0 - max(0.0, rep_obs.residual_shift_px - 0.5) * 0.25, 0.35, 1.0))
        seasonal_factor = float(np.clip(1.0 - 0.5 * seasonal_similarity, 0.4, 1.0))
        persistence_ratio = (
            float(min(1.0, (len(supporting_obs) + 1) / (config.min_later_observations + 1)))
            if config.enable_persistence
            else 1.0
        )
        signal_agreement = float(
            np.clip(
                0.5 * min(1.0, rep_obs.fused_score * 1.4)
                + 0.3 * min(1.0, rep_obs.embedding_dist * 3.5)
                + 0.2 * persistence_ratio,
                0.0,
                1.0,
            )
        )
        confidence = round(
            float(
                np.clip(
                    (0.55 * rep_obs.fused_score + 0.45 * signal_agreement)
                    * valid_factor
                    * reg_penalty
                    * seasonal_factor
                    * (0.45 + 0.55 * persistence_ratio),
                    0.0,
                    0.99,
                )
            ),
            4,
        )

        is_suppressed = (
            is_seasonal_only
            or reg_suppressed
            or persistence_suppressed
            or confidence < config.confidence_threshold
        )
        if is_suppressed:
            max_cloud_shadow_sum = max(
                (o.cloud_fraction + o.shadow_fraction for o in timeline), default=0.0
            )
            matching_reasons = _resolve_suppression_reasons(
                {
                    "cloud/shadow": (
                        max_cloud_seen >= 0.10
                        or max_shadow_seen >= 0.08
                        or max_cloud_shadow_sum >= 0.10
                    ),
                    "haze": max_haze_seen >= 0.20,
                    "snow_like_bright_patch": max_snow_seen >= 0.04,
                    "registration": reg_suppressed or rep_obs.residual_shift_px > 0.8,
                    "sensor": (
                        not config.enable_normalization
                        and any(o.sensor != ref_scene.sensor for o in timeline)
                    ),
                    "seasonal": (
                        is_seasonal_only
                        or (
                            config.enable_seasonal_suppression
                            and seasonal_similarity >= 0.65
                            and rep_obs.vegetation_only_ratio > 0.50
                        )
                    ),
                    "insufficient_persistence": persistence_suppressed,
                },
                fallback_if_empty=True,
            )
            suppression_reason: str | None = matching_reasons[0]
        else:
            matching_reasons = []
            suppression_reason = None

        status = "pending" if suppression_reason is None else "suppressed"
        change_type = _classify_change(rep_obs)
        px_bbox = rep_obs.local_bbox or cell_px_bbox

        if config.enable_seasonal_suppression:
            cell_confounders.append("seasonal vegetation cycle checked")

        candidates.append(
            DetectedCandidate(
                candidate_id=f"cand_{cand_counter:03d}",
                cell_id=cell_id,
                scene_before_id=before_scene.scene_id,
                scene_after_id=first_obs.scene_id,
                before_idx=before_idx,
                first_visible_idx=first_visible_idx,
                before_date=before_scene.captured_at,
                after_date=first_obs.captured_at,
                change_type=change_type,
                change_score=rep_obs.fused_score,
                confidence=confidence,
                status=status,
                suppression_reason=suppression_reason,
                residual_shift_px=rep_obs.residual_shift_px,
                pixel_bbox=px_bbox,
                geo_bbox=_cell_geo_bbox(ref_scene.transform, px_bbox),
                change_mask=rep_obs.change_mask,
                explanation={
                    "signals_used": [
                        f"ndvi_delta ({rep_obs.mean_d_ndvi:+.3f})",
                        f"ndwi_delta ({rep_obs.mean_d_ndwi:+.3f})",
                        f"brightness_delta ({rep_obs.mean_d_bright:+.3f})",
                        f"built_up_delta ({rep_obs.mean_d_built:+.3f})",
                        f"embedding_dist ({rep_obs.embedding_dist:.3f})",
                    ],
                    "confounders_suppressed": cell_confounders,
                    "processing_steps": _steps_list(config),
                    "last_clear_before_date": before_scene.captured_at,
                    "first_visible_date": first_obs.captured_at,
                    "supporting_later_observations": len(supporting_obs),
                    "blob_area_px": rep_obs.blob_area_px,
                    "residual_shift_px": rep_obs.residual_shift_px,
                    "suppression_reason": suppression_reason,
                    "matching_suppression_reasons": matching_reasons,
                },
            )
        )
        cand_counter += 1

    return candidates


def _steps_list(config: ChangeAnalysisConfig) -> list[str]:
    steps: list[str] = []
    if config.enable_registration:
        steps.append("co_registration_phase_correlation")
    if config.enable_normalization:
        steps.append("radiometric_histogram_matching")
    if config.enable_quality_masks:
        steps.append("quality_masks_cloud_shadow_haze_snow")
    steps.append("fused_index_and_embedding_evidence")
    if config.enable_seasonal_suppression:
        steps.append("seasonal_cycle_suppression")
    if config.enable_persistence:
        steps.append(f"temporal_persistence_min_{config.min_later_observations}_obs")
    return steps
