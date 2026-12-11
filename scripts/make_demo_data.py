"""Deterministic generator for the TerraLens Synthetic demo archive.

Generates 8 multi-temporal 4-band (R, G, B, NIR) uint16 GeoTIFF scenes at
1024x1024 px (6 m/px, EPSG:32643), realistic textured base land cover,
known persistent & edge-case changes, confounding phenomena, ground-truth JSON
annotations, and visual preview PNGs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, gaussian_filter, shift


SCHEMA_VERSION = "1.0.0"
DATASET_LABEL = "Synthetic demo archive"

IMG_SIZE = 1024
CELL_SIZE = 256
GRID_N = 4
PIXEL_SIZE_M = 6.0
ORIGIN_X = 500000.0
ORIGIN_Y = 3000000.0
EPSG_CODE = 32643
MAX_REFLECTANCE = 10000

ACQUISITIONS: list[dict[str, Any]] = [
    {"idx": 0, "scene_id": "scene_001", "sensor": "SensorA", "date": "2023-01-15", "dt": "2023-01-15T05:30:00Z", "month": 1},
    {"idx": 1, "scene_id": "scene_002", "sensor": "SensorB", "date": "2023-04-15", "dt": "2023-04-15T05:30:00Z", "month": 4},
    {"idx": 2, "scene_id": "scene_003", "sensor": "SensorA", "date": "2023-07-15", "dt": "2023-07-15T05:30:00Z", "month": 7},
    {"idx": 3, "scene_id": "scene_004", "sensor": "SensorB", "date": "2023-10-15", "dt": "2023-10-15T05:30:00Z", "month": 10},
    {"idx": 4, "scene_id": "scene_005", "sensor": "SensorA", "date": "2024-01-15", "dt": "2024-01-15T05:30:00Z", "month": 1},
    {"idx": 5, "scene_id": "scene_006", "sensor": "SensorB", "date": "2024-04-15", "dt": "2024-04-15T05:30:00Z", "month": 4},
    {"idx": 6, "scene_id": "scene_007", "sensor": "SensorA", "date": "2024-07-15", "dt": "2024-07-15T05:30:00Z", "month": 7},
    {"idx": 7, "scene_id": "scene_008", "sensor": "SensorB", "date": "2024-10-15", "dt": "2024-10-15T05:30:00Z", "month": 10},
]

SENSOR_PARAMS: dict[str, dict[str, Any]] = {
    "SensorA": {
        "gain": [1.0, 1.0, 1.0, 1.0],
        "offset": [0.0, 0.0, 0.0, 0.0],
        "nir_response_scale": 1.0,
    },
    "SensorB": {
        "gain": [0.96, 1.02, 1.03, 0.93],
        "offset": [65.0, 80.0, 95.0, 75.0],
        "nir_response_scale": 0.93,
    },
}


@dataclass(frozen=True)
class ChangeSpec:
    id: str
    change_type: str
    pixel_bbox: tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    onset_acquisition: int
    first_visible_acquisition: int
    expected_report: bool
    reason: str
    split: str


@dataclass(frozen=True)
class ConfounderSpec:
    id: str
    confounder_type: str
    scene_indices: tuple[int, ...]
    pixel_bbox: tuple[int, int, int, int]
    split: str
    params: dict[str, Any]


CHANGE_SPECS: list[ChangeSpec] = [
    ChangeSpec(
        id="chg_001",
        change_type="construction",
        pixel_bbox=(348, 296, 464, 396),
        onset_acquisition=1,
        first_visible_acquisition=1,
        expected_report=True,
        reason="persistent_new_riverside_structures",
        split="train",
    ),
    ChangeSpec(
        id="chg_002",
        change_type="construction",
        pixel_bbox=(376, 616, 480, 716),
        onset_acquisition=2,
        first_visible_acquisition=3,
        expected_report=True,
        reason="cloud_occluded_at_onset_persists_after",
        split="val",
    ),
    ChangeSpec(
        id="chg_003",
        change_type="clearance",
        pixel_bbox=(556, 44, 704, 172),
        onset_acquisition=2,
        first_visible_acquisition=2,
        expected_report=True,
        reason="persistent_forest_clearance",
        split="train",
    ),
    ChangeSpec(
        id="chg_004",
        change_type="clearance",
        pixel_bbox=(836, 288, 976, 412),
        onset_acquisition=4,
        first_visible_acquisition=4,
        expected_report=True,
        reason="persistent_forest_clearance",
        split="test",
    ),
    ChangeSpec(
        id="chg_005",
        change_type="water_extent_variation",
        pixel_bbox=(524, 316, 656, 476),
        onset_acquisition=3,
        first_visible_acquisition=3,
        expected_report=True,
        reason="persistent_lake_expansion",
        split="train",
    ),
    ChangeSpec(
        id="chg_006",
        change_type="water_extent_variation",
        pixel_bbox=(264, 96, 372, 224),
        onset_acquisition=5,
        first_visible_acquisition=5,
        expected_report=True,
        reason="persistent_river_channel_widening",
        split="test",
    ),
    ChangeSpec(
        id="chg_007",
        change_type="road_development",
        pixel_bbox=(360, 844, 620, 896),
        onset_acquisition=3,
        first_visible_acquisition=3,
        expected_report=True,
        reason="persistent_new_connector_road",
        split="val",
    ),
    ChangeSpec(
        id="chg_008",
        change_type="road_development",
        pixel_bbox=(784, 172, 956, 228),
        onset_acquisition=4,
        first_visible_acquisition=4,
        expected_report=True,
        reason="persistent_new_access_spur",
        split="train",
    ),
    ChangeSpec(
        id="chg_009",
        change_type="construction",
        pixel_bbox=(804, 824, 916, 928),
        onset_acquisition=7,
        first_visible_acquisition=7,
        expected_report=False,
        reason="insufficient_persistence",
        split="test",
    ),
]


CONFOUNDER_SPECS: list[ConfounderSpec] = [
    ConfounderSpec(
        id="nc_001",
        confounder_type="seasonal_vegetation",
        scene_indices=(0, 1, 2, 3, 4, 5, 6, 7),
        pixel_bbox=(0, 512, 256, 1024),
        split="train",
        params={"region": "west_farmland"},
    ),
    ConfounderSpec(
        id="nc_002",
        confounder_type="seasonal_vegetation",
        scene_indices=(0, 1, 2, 3, 4, 5, 6, 7),
        pixel_bbox=(768, 0, 1024, 512),
        split="val",
        params={"region": "east_forest"},
    ),
    ConfounderSpec(
        id="nc_003",
        confounder_type="cloud_and_shadow",
        scene_indices=(2,),
        pixel_bbox=(272, 540, 496, 756),
        split="train",
        params={"cloud_center": (392, 650), "cloud_rx": 64, "cloud_ry": 52, "shadow_dx": 28, "shadow_dy": 32},
    ),
    ConfounderSpec(
        id="nc_004",
        confounder_type="cloud_and_shadow",
        scene_indices=(4,),
        pixel_bbox=(536, 272, 744, 488),
        split="test",
        params={"cloud_center": (625, 365), "cloud_rx": 58, "cloud_ry": 46, "shadow_dx": 26, "shadow_dy": 30},
    ),
    ConfounderSpec(
        id="nc_005",
        confounder_type="cloud_and_shadow",
        scene_indices=(5,),
        pixel_bbox=(528, 528, 752, 748),
        split="val",
        params={"cloud_center": (628, 622), "cloud_rx": 68, "cloud_ry": 54, "shadow_dx": 28, "shadow_dy": 32},
    ),
    ConfounderSpec(
        id="nc_006",
        confounder_type="haze",
        scene_indices=(3,),
        pixel_bbox=(0, 0, 512, 512),
        split="test",
        params={"veil": 520.0, "contrast": 0.84},
    ),
    ConfounderSpec(
        id="nc_007",
        confounder_type="haze",
        scene_indices=(6,),
        pixel_bbox=(512, 512, 1024, 1024),
        split="train",
        params={"veil": 460.0, "contrast": 0.86},
    ),
    ConfounderSpec(
        id="nc_008",
        confounder_type="registration_shift",
        scene_indices=(1, 3, 5, 7),
        pixel_bbox=(0, 0, 1024, 1024),
        split="test",
        params={"shifts": {1: (2, -1), 3: (-2, 1), 5: (1, 2), 7: (-1, -2)}},
    ),
    ConfounderSpec(
        id="nc_009",
        confounder_type="sensor_difference",
        scene_indices=(1, 3, 5, 7),
        pixel_bbox=(0, 256, 256, 512),
        split="train",
        params={"sensor": "SensorB"},
    ),
    ConfounderSpec(
        id="nc_010",
        confounder_type="snow_like_bright_patch",
        scene_indices=(4,),
        pixel_bbox=(552, 804, 728, 964),
        split="test",
        params={"center": (640, 884), "rx": 54, "ry": 42},
    ),
]


def pixel_bbox_to_cells(bbox: tuple[int, int, int, int]) -> list[str]:
    x_min, y_min, x_max, y_max = bbox
    cells: list[str] = []
    for row in range(GRID_N):
        cy0, cy1 = row * CELL_SIZE, (row + 1) * CELL_SIZE
        if y_max <= cy0 or y_min >= cy1:
            continue
        for col in range(GRID_N):
            cx0, cx1 = col * CELL_SIZE, (col + 1) * CELL_SIZE
            if x_max <= cx0 or x_min >= cx1:
                continue
            cells.append(f"r{row}c{col}")
    return cells


def pixel_bbox_to_geo_bbox(bbox: tuple[int, int, int, int]) -> list[float]:
    x_min, y_min, x_max, y_max = bbox
    west = ORIGIN_X + x_min * PIXEL_SIZE_M
    east = ORIGIN_X + x_max * PIXEL_SIZE_M
    north = ORIGIN_Y - y_min * PIXEL_SIZE_M
    south = ORIGIN_Y - y_max * PIXEL_SIZE_M
    return [west, south, east, north]


def fbm_noise(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Create multi-octave smooth noise normalized roughly to [-1, 1]."""
    acc = np.zeros(shape, dtype=np.float32)
    weights = [(48.0, 0.50), (18.0, 0.30), (6.0, 0.15), (1.8, 0.05)]
    for sigma, weight in weights:
        raw = rng.standard_normal(shape).astype(np.float32)
        smooth = gaussian_filter(raw, sigma=sigma, mode="reflect")
        std = float(np.std(smooth))
        if std > 1e-6:
            smooth /= std
        acc += weight * smooth
    return acc


def build_base_masks(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Construct static base land-cover masks and textured layers."""
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)

    # 1. Meandering river flowing roughly N->S through col 0..1
    river_center_x = (
        180.0
        + 135.0 * np.sin(yy / 195.0 + 0.35)
        + 42.0 * np.cos(yy / 85.0)
        + 0.11 * yy
    )
    river_half_width = 21.0 + 4.5 * np.sin(yy / 70.0)
    river_dist = np.abs(xx - river_center_x)
    river_mask = river_dist <= river_half_width

    # 2. Organic lake in r1c2 (x: 540..735, y: 295..460)
    lake_noise = fbm_noise(rng, (IMG_SIZE, IMG_SIZE))
    lake_norm = ((xx - 638.0) / 86.0) ** 2 + ((yy - 378.0) / 68.0) ** 2 + 0.16 * lake_noise
    lake_mask = lake_norm <= 1.0

    # 3. Forest in r0c2, r0c3, r1c3 (away from lake & river)
    forest_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    forest_boundary = 520.0 + 28.0 * np.sin(yy / 42.0) + 18.0 * lake_noise
    forest_mask[(yy < 268.0) & (xx > forest_boundary)] = True
    forest_mask[(yy >= 268.0) & (yy < 496.0) & (xx > 756.0 + 22.0 * np.cos(yy / 38.0))] = True
    forest_mask &= ~lake_mask & ~river_mask

    # 4. Farmland parcels in r2c0, r3c0, r2c2
    farmland_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    parcel_id = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int32)
    pid = 1
    # West farmland (r2c0, r3c0, avoiding river)
    for py0 in range(524, 1004, 68):
        for px0 in range(18, 240, 74):
            py1 = min(py0 + 62, 1012)
            px1 = min(px0 + 68, 246)
            farmland_mask[py0:py1, px0:px1] = True
            parcel_id[py0:py1, px0:px1] = pid
            pid += 1
    # Central-east farmland (r2c2)
    for py0 in range(588, 756, 56):
        for px0 in range(524, 752, 76):
            py1 = min(py0 + 50, 760)
            px1 = min(px0 + 70, 756)
            farmland_mask[py0:py1, px0:px1] = True
            parcel_id[py0:py1, px0:px1] = pid
            pid += 1
    farmland_mask &= ~river_mask & ~lake_mask

    # 5. Road network (E-W arterial y~558, N-S arterial x~818, plus feeder spurs)
    road_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    ew_y = 556.0 + 7.0 * np.sin(xx / 180.0)
    road_mask[np.abs(yy - ew_y) <= 6.5] = True
    ns_x = 818.0 + 6.0 * np.cos(yy / 210.0)
    road_mask[(yy >= 190.0) & (yy <= 990.0) & (np.abs(xx - ns_x) <= 6.0)] = True
    # Feeder road to r1c0 township & r0c1 settlement
    road_mask[(xx >= 60.0) & (xx <= 818.0) & (np.abs(yy - 270.0) <= 4.5)] = True
    road_mask[(yy >= 90.0) & (yy <= 556.0) & (np.abs(xx - 110.0) <= 4.5)] = True
    # Clear farmland under road
    farmland_mask &= ~road_mask
    forest_mask &= ~road_mask

    # 6. Building clusters (r1c0, r0c1, r2c3)
    building_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    roof_tone = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    cluster_boxes = [
        # r1c0 township
        (40, 292, 200, 468, 22),
        # r0c1 riverside settlement
        (376, 48, 492, 168, 14),
        # r2c3 commercial/industrial cluster
        (842, 592, 996, 744, 18),
    ]
    for bx0, by0, bx1, by1, count in cluster_boxes:
        for _ in range(count):
            bw = int(rng.integers(14, 30))
            bh = int(rng.integers(12, 26))
            rx = int(rng.integers(bx0, max(bx0 + 1, bx1 - bw)))
            ry = int(rng.integers(by0, max(by0 + 1, by1 - bh)))
            sub_water = river_mask[ry : ry + bh, rx : rx + bw]
            sub_road = road_mask[ry : ry + bh, rx : rx + bw]
            if np.any(sub_water) or np.any(sub_road):
                continue
            building_mask[ry : ry + bh, rx : rx + bw] = True
            roof_tone[ry : ry + bh, rx : rx + bw] = float(rng.uniform(0.82, 1.28))

    farmland_mask &= ~building_mask
    forest_mask &= ~building_mask

    # 7. Vehicle concentration patches on open ground (present in ALL scenes)
    vehicle_pad_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    vehicle_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    vehicle_yards = [
        (560, 810, 680, 910, 26),   # r3c2 logistics yard
        (840, 775, 965, 865, 24),   # r3c3 staging yard
        (55, 455, 165, 515, 20),    # r1c0 transit lot
        (850, 520, 960, 580, 18),   # r2c3 depot lot
    ]
    for vx0, vy0, vx1, vy1, count in vehicle_yards:
        vehicle_pad_mask[vy0:vy1, vx0:vx1] = True
        for _ in range(count):
            vw = int(rng.integers(4, 8))
            vh = int(rng.integers(6, 11))
            rx = int(rng.integers(vx0 + 4, max(vx0 + 5, vx1 - vw - 4)))
            ry = int(rng.integers(vy0 + 4, max(vy0 + 5, vy1 - vh - 4)))
            vehicle_mask[ry : ry + vh, rx : rx + vw] = True

    farmland_mask &= ~vehicle_pad_mask
    forest_mask &= ~vehicle_pad_mask
    building_mask &= ~vehicle_pad_mask

    return {
        "river": river_mask,
        "lake": lake_mask,
        "water": river_mask | lake_mask,
        "forest": forest_mask,
        "farmland": farmland_mask,
        "parcel_id": parcel_id,
        "road": road_mask,
        "buildings": building_mask,
        "roof_tone": roof_tone,
        "vehicle_pad": vehicle_pad_mask,
        "vehicles": vehicle_mask,
        "tex_a": fbm_noise(rng, (IMG_SIZE, IMG_SIZE)),
        "tex_b": fbm_noise(rng, (IMG_SIZE, IMG_SIZE)),
        "river_center_x": river_center_x,
        "river_half_width": river_half_width,
        "lake_norm": lake_norm,
    }


def apply_building_patch(
    img: np.ndarray,
    new_bldg_mask: np.ndarray,
    rng_seed: int,
    bbox: tuple[int, int, int, int],
) -> None:
    """Paint crisp concrete apron + multi-building roofs inside bbox."""
    x0, y0, x1, y1 = bbox
    local_rng = np.random.default_rng(rng_seed)
    # Compacted concrete/gravel pad
    pad_slice = img[:, y0:y1, x0:x1]
    h, w = y1 - y0, x1 - x0
    gravel = local_rng.normal(0.0, 90.0, size=(h, w)).astype(np.float32)
    pad_slice[0] = 2450.0 + gravel
    pad_slice[1] = 2350.0 + gravel
    pad_slice[2] = 2200.0 + gravel
    pad_slice[3] = 2150.0 + gravel

    # 5-8 distinct rectangular roofs
    for _ in range(7):
        bw = int(local_rng.integers(16, 30))
        bh = int(local_rng.integers(14, 26))
        rx = int(local_rng.integers(x0 + 6, max(x0 + 7, x1 - bw - 6)))
        ry = int(local_rng.integers(y0 + 6, max(y0 + 7, y1 - bh - 6)))
        tone = float(local_rng.uniform(0.85, 1.25))
        new_bldg_mask[ry : ry + bh, rx : rx + bw] = True
        img[0, ry : ry + bh, rx : rx + bw] = 3550.0 * tone
        img[1, ry : ry + bh, rx : rx + bw] = 3400.0 * tone
        img[2, ry : ry + bh, rx : rx + bw] = 3300.0 * tone
        img[3, ry : ry + bh, rx : rx + bw] = 2150.0 * tone


def render_scene(
    acq: dict[str, Any],
    masks: dict[str, np.ndarray],
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Render a 4x1024x1024 float32 reflectance scene and dynamic state masks."""
    idx = int(acq["idx"])
    month = int(acq["month"])
    scene_rng = np.random.default_rng(seed * 1009 + idx * 97 + 17)

    tex_a = masks["tex_a"]
    tex_b = masks["tex_b"]
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)

    # Seasonal vegetation modulation (Jan=0.68, Apr=0.84, Jul=1.05, Oct=0.90)
    season_phase = {1: 0.0, 4: 0.45, 7: 1.0, 10: 0.65}[month]
    # Bare soil backdrop
    img = np.zeros((4, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    img[0] = 2780.0 + 260.0 * tex_a + 90.0 * tex_b
    img[1] = 2420.0 + 220.0 * tex_a + 80.0 * tex_b
    img[2] = 1920.0 + 180.0 * tex_a + 70.0 * tex_b
    img[3] = 3050.0 + 250.0 * tex_a + 80.0 * tex_b

    # Farmland parcels with seasonal crop cycle
    farm_mask = masks["farmland"]
    parcel_id = masks["parcel_id"]
    crop_rows = 120.0 * np.sin((yy + xx * 0.25) / 3.5)
    parcel_phase = np.sin(parcel_id.astype(np.float32) * 1.7 + season_phase * math.pi)
    farm_greenness = np.clip(0.35 + 0.55 * season_phase + 0.22 * parcel_phase, 0.15, 1.15)
    img[0, farm_mask] = (1850.0 - 950.0 * farm_greenness + 120.0 * tex_b)[farm_mask]
    img[1, farm_mask] = (1700.0 + 320.0 * farm_greenness + crop_rows + 110.0 * tex_b)[farm_mask]
    img[2, farm_mask] = (1350.0 - 420.0 * farm_greenness + 90.0 * tex_b)[farm_mask]
    img[3, farm_mask] = (2350.0 + 2300.0 * farm_greenness + 160.0 * tex_a)[farm_mask]

    # Dense forest with seasonal foliage modulation (still strongly vegetated year-round)
    forest_mask = masks["forest"].copy()
    canopy_speckle = 260.0 * np.sin(xx / 4.0) * np.cos(yy / 4.0) + 210.0 * tex_b
    f_vigour = 0.80 + 0.22 * season_phase
    img[0, forest_mask] = (620.0 - 110.0 * season_phase + 75.0 * tex_a)[forest_mask]
    img[1, forest_mask] = (1180.0 * f_vigour + 130.0 * canopy_speckle / 260.0)[forest_mask]
    img[2, forest_mask] = (540.0 + 55.0 * tex_a)[forest_mask]
    img[3, forest_mask] = (4350.0 * f_vigour + 420.0 * tex_a + canopy_speckle)[forest_mask]

    # Water (river + lake)
    water_mask = masks["water"].copy()
    img[0, water_mask] = (410.0 + 45.0 * tex_b)[water_mask]
    img[1, water_mask] = (680.0 + 60.0 * tex_b)[water_mask]
    img[2, water_mask] = (860.0 + 75.0 * tex_b)[water_mask]
    img[3, water_mask] = (220.0 + 35.0 * tex_b)[water_mask]

    # Roads
    road_mask = masks["road"].copy()
    img[0, road_mask] = (1580.0 + 70.0 * tex_b)[road_mask]
    img[1, road_mask] = (1540.0 + 70.0 * tex_b)[road_mask]
    img[2, road_mask] = (1490.0 + 70.0 * tex_b)[road_mask]
    img[3, road_mask] = (1680.0 + 70.0 * tex_b)[road_mask]

    # Base buildings
    bldg_mask = masks["buildings"].copy()
    rtone = masks["roof_tone"]
    img[0, bldg_mask] = (3250.0 * rtone + 90.0 * tex_b)[bldg_mask]
    img[1, bldg_mask] = (3100.0 * rtone + 90.0 * tex_b)[bldg_mask]
    img[2, bldg_mask] = (2980.0 * rtone + 90.0 * tex_b)[bldg_mask]
    img[3, bldg_mask] = (2050.0 * rtone + 80.0 * tex_b)[bldg_mask]

    # Vehicle concentration pads & bright vehicles (present in ALL scenes)
    vpad = masks["vehicle_pad"]
    veh = masks["vehicles"]
    img[0, vpad] = (1450.0 + 80.0 * tex_b)[vpad]
    img[1, vpad] = (1420.0 + 80.0 * tex_b)[vpad]
    img[2, vpad] = (1380.0 + 80.0 * tex_b)[vpad]
    img[3, vpad] = (1520.0 + 80.0 * tex_b)[vpad]

    img[0, veh] = (6400.0 + 350.0 * tex_b)[veh]
    img[1, veh] = (6300.0 + 350.0 * tex_b)[veh]
    img[2, veh] = (6150.0 + 350.0 * tex_b)[veh]
    img[3, veh] = (4900.0 + 250.0 * tex_b)[veh]

    # --- Inject TRUE CHANGES active at this scene index ---
    new_constructions = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    for chg in CHANGE_SPECS:
        if idx < chg.onset_acquisition:
            continue
        x0, y0, x1, y1 = chg.pixel_bbox
        if chg.change_type == "construction":
            apply_building_patch(
                img,
                new_constructions,
                seed * 100 + int(chg.id.split("_")[1]),
                chg.pixel_bbox,
            )
            bldg_mask |= new_constructions
        elif chg.change_type == "clearance":
            patch = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
            patch[y0:y1, x0:x1] = True
            patch &= forest_mask
            forest_mask &= ~patch
            img[0, patch] = (3250.0 + 240.0 * tex_a)[patch]
            img[1, patch] = (2750.0 + 200.0 * tex_a)[patch]
            img[2, patch] = (2120.0 + 160.0 * tex_a)[patch]
            img[3, patch] = (3150.0 + 220.0 * tex_a)[patch]
        elif chg.change_type == "water_extent_variation":
            if chg.id == "chg_005":
                # Lake expansion southwestward inside bbox
                sub = (
                    (((xx - 588.0) / 56.0) ** 2 + ((yy - 396.0) / 68.0) ** 2 + 0.14 * tex_a)
                    <= 1.0
                )
                sub &= (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
            else:
                # River channel widening in r0c1
                rcx = masks["river_center_x"]
                rw = masks["river_half_width"] + 28.0
                sub = (np.abs(xx - rcx) <= rw) & (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
            water_mask |= sub
            forest_mask &= ~sub
            img[0, sub] = (390.0 + 40.0 * tex_b)[sub]
            img[1, sub] = (650.0 + 55.0 * tex_b)[sub]
            img[2, sub] = (840.0 + 70.0 * tex_b)[sub]
            img[3, sub] = (210.0 + 30.0 * tex_b)[sub]
        elif chg.change_type == "road_development":
            if chg.id == "chg_007":
                # Straight-ish diagonal connector across r3c1 -> r3c2
                line_y = 870.0 + 12.0 * np.sin((xx - x0) / 80.0)
                sub = (np.abs(yy - line_y) <= 7.0) & (xx >= x0) & (xx < x1)
            else:
                # Eastward access spur in r0c3
                line_y = 200.0 + 6.0 * np.cos((xx - x0) / 60.0)
                sub = (np.abs(yy - line_y) <= 6.5) & (xx >= x0) & (xx < x1)
            road_mask |= sub
            forest_mask &= ~sub
            img[0, sub] = (1560.0 + 65.0 * tex_b)[sub]
            img[1, sub] = (1520.0 + 65.0 * tex_b)[sub]
            img[2, sub] = (1470.0 + 65.0 * tex_b)[sub]
            img[3, sub] = (1650.0 + 65.0 * tex_b)[sub]

    # --- Inject CONFOUNDERS ---
    cloud_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)

    for conf in CONFOUNDER_SPECS:
        if idx not in conf.scene_indices:
            continue
        if conf.confounder_type == "cloud_and_shadow":
            cx, cy = conf.params["cloud_center"]
            rx, ry = conf.params["cloud_rx"], conf.params["cloud_ry"]
            sdx, sdy = conf.params["shadow_dx"], conf.params["shadow_dy"]
            c_dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + 0.25 * tex_a
            c_alpha = np.clip(1.0 - c_dist, 0.0, 1.0)
            c_alpha = gaussian_filter(c_alpha, sigma=4.0)
            s_dist = ((xx - (cx + sdx)) / (rx * 0.95)) ** 2 + ((yy - (cy + sdy)) / (ry * 0.95)) ** 2 + 0.20 * tex_a
            s_alpha = np.clip(1.0 - s_dist, 0.0, 1.0)
            s_alpha = gaussian_filter(s_alpha, sigma=4.0) * (1.0 - c_alpha)
            # Shadow darkening first
            shadow_factor = 1.0 - 0.72 * np.clip(s_alpha * 1.4, 0.0, 1.0)
            img *= shadow_factor[None, :, :]
            # Cloud brightening
            c_blend = np.clip(c_alpha * 1.65, 0.0, 1.0)
            for b, target_val in enumerate([8700.0, 8850.0, 9050.0, 8600.0]):
                img[b] = img[b] * (1.0 - c_blend) + target_val * c_blend
            cloud_mask |= (c_blend > 0.25) | (s_alpha > 0.25)
        elif conf.confounder_type == "haze":
            x0, y0, x1, y1 = conf.pixel_bbox
            veil = float(conf.params["veil"])
            contrast = float(conf.params["contrast"])
            # Smooth edge falloff inside bbox
            mask_h = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
            mask_h[y0:y1, x0:x1] = 1.0
            mask_h = gaussian_filter(mask_h, sigma=18.0)
            for b in range(4):
                b_veil = veil * (1.0 if b < 3 else 0.55)
                hazed = img[b] * contrast + b_veil
                img[b] = img[b] * (1.0 - mask_h) + hazed * mask_h
        elif conf.confounder_type == "snow_like_bright_patch":
            cx, cy = conf.params["center"]
            rx, ry = conf.params["rx"], conf.params["ry"]
            p_dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + 0.22 * tex_b
            p_alpha = np.clip((1.0 - p_dist) * 1.4, 0.0, 1.0)
            p_alpha = gaussian_filter(p_alpha, sigma=2.5)
            for b, sval in enumerate([7800.0, 8150.0, 8500.0, 6900.0]):
                img[b] = img[b] * (1.0 - p_alpha) + sval * p_alpha

    # Sensor gain/offset differences
    sp = SENSOR_PARAMS[acq["sensor"]]
    for b in range(4):
        scale = sp["gain"][b]
        img[b] = img[b] * scale + sp["offset"][b]

    # Additive per-pixel sensor read noise
    noise = scene_rng.normal(0.0, 38.0, size=img.shape).astype(np.float32)
    img += noise

    # Whole-scene 1-3 px registration shift confounder
    for conf in CONFOUNDER_SPECS:
        if conf.confounder_type == "registration_shift" and idx in conf.scene_indices:
            dx, dy = conf.params["shifts"][idx]
            for b in range(4):
                img[b] = shift(img[b], shift=(dy, dx), order=1, mode="nearest")

    img = np.clip(np.rint(img), 0, MAX_REFLECTANCE).astype(np.uint16)

    state_masks = {
        "water": water_mask,
        "forest": forest_mask,
        "farmland": farm_mask,
        "road": road_mask,
        "buildings": bldg_mask,
        "vehicles": veh,
        "new_constructions": new_constructions,
        "cloud": cloud_mask,
    }
    return img, state_masks


def write_geotiff(
    out_path: Path,
    data: np.ndarray,
    acq: dict[str, Any],
    seed: int,
) -> str:
    """Write tiled deflate-compressed 4-band uint16 GeoTIFF and return sha256."""
    transform = from_origin(ORIGIN_X, ORIGIN_Y, PIXEL_SIZE_M, PIXEL_SIZE_M)
    crs = CRS.from_epsg(EPSG_CODE)
    profile = {
        "driver": "GTiff",
        "height": IMG_SIZE,
        "width": IMG_SIZE,
        "count": 4,
        "dtype": rasterio.uint16,
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)
        for band_idx, desc in enumerate(["Red", "Green", "Blue", "NIR"], start=1):
            dst.set_band_description(band_idx, desc)
        dst.update_tags(
            ACQUISITION_DATETIME=acq["dt"],
            SENSOR=acq["sensor"],
            SCENE_ID=acq["scene_id"],
            DATASET=DATASET_LABEL,
            GENERATOR_SEED=str(seed),
        )
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return digest


def percentile_rgb(data: np.ndarray) -> Image.Image:
    """Stretch bands 1-3 (R,G,B) using 2nd-98th percentile to an 8-bit PIL Image."""
    rgb = data[:3].astype(np.float32)
    out = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for b in range(3):
        lo, hi = np.percentile(rgb[b], (2.0, 98.0))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((rgb[b] - lo) / (hi - lo), 0.0, 1.0)
        out[:, :, b] = (norm * 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def render_scene_preview(
    data: np.ndarray,
    acq: dict[str, Any],
    out_path: Path,
) -> Image.Image:
    """Draw 4x4 cell grid, GT boxes (green=change, orange=confounder), and caption."""
    img = percentile_rgb(data)
    caption_h = 44
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE + caption_h), (11, 16, 32))
    canvas.paste(img, (0, caption_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=18)
        small_font = ImageFont.load_default(size=13)
    except TypeError:  # pragma: no cover - older Pillow fallback
        font = ImageFont.load_default()
        small_font = font

    caption = f"{acq['scene_id']} | {acq['sensor']} | {acq['date']} | {DATASET_LABEL}"
    draw.text((16, 12), caption, fill=(241, 245, 249), font=font)

    # Light 4x4 cell grid
    for i in range(1, GRID_N):
        pos = i * CELL_SIZE
        draw.line([(pos, caption_h), (pos, caption_h + IMG_SIZE)], fill=(180, 200, 220), width=1)
        draw.line([(0, caption_h + pos), (IMG_SIZE, caption_h + pos)], fill=(180, 200, 220), width=1)

    for row in range(GRID_N):
        for col in range(GRID_N):
            draw.text(
                (col * CELL_SIZE + 8, caption_h + row * CELL_SIZE + 6),
                f"r{row}c{col}",
                fill=(226, 232, 240),
                font=small_font,
            )

    idx = int(acq["idx"])
    # Confounders in orange
    for conf in CONFOUNDER_SPECS:
        if idx in conf.scene_indices:
            x0, y0, x1, y1 = conf.pixel_bbox
            if (x1 - x0) == IMG_SIZE and (y1 - y0) == IMG_SIZE:
                continue  # skip full-frame border clutter for registration shift
            draw.rectangle(
                [x0, caption_h + y0, x1, caption_h + y1],
                outline=(245, 158, 11),
                width=3,
            )
            draw.text(
                (x0 + 4, caption_h + y0 + 4),
                f"{conf.id}:{conf.confounder_type}",
                fill=(245, 158, 11),
                font=small_font,
            )

    # True changes in green (active in this scene)
    for chg in CHANGE_SPECS:
        if idx >= chg.onset_acquisition:
            x0, y0, x1, y1 = chg.pixel_bbox
            draw.rectangle(
                [x0, caption_h + y0, x1, caption_h + y1],
                outline=(34, 197, 94),
                width=3,
            )
            draw.text(
                (x0 + 4, caption_h + max(0, y1 - 18)),
                f"{chg.id}:{chg.change_type}",
                fill=(34, 197, 94),
                font=small_font,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "PNG")
    return canvas


def build_timeline_overview(previews: list[Image.Image], out_path: Path) -> None:
    """Compose a 2x4 timeline overview PNG from the 8 scene previews."""
    thumb_w, thumb_h = 512, 534
    cols, rows = 4, 2
    pad = 16
    sheet = Image.new(
        "RGB",
        (cols * thumb_w + (cols + 1) * pad, rows * thumb_h + (rows + 1) * pad),
        (11, 16, 32),
    )
    for i, prev in enumerate(previews):
        r, c = divmod(i, cols)
        resized = prev.resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        sheet.paste(resized, (pad + c * (thumb_w + pad), pad + r * (thumb_h + pad)))
    sheet.save(out_path, "PNG")


def compute_retrieval_relevance(
    per_scene_masks: list[dict[str, np.ndarray]],
    river_mask: np.ndarray,
) -> dict[str, Any]:
    """Derive graded relevance (2=clear, 1=partial) directly from generated pixel masks."""
    # Distance in pixels to the base river channel for river-adjacent construction
    dist_to_river = distance_transform_edt(~river_mask)
    near_river = dist_to_river <= 165.0

    query_defs = [
        "newly built structures near a river",
        "large vehicle concentrations on open ground",
        "water bodies",
        "dense forest",
        "road network",
        "farmland",
    ]
    all_scene_ids = [acq["scene_id"] for acq in ACQUISITIONS]
    queries_out: list[dict[str, Any]] = []

    for query in query_defs:
        cell_entries: list[dict[str, Any]] = []
        for row in range(GRID_N):
            y0, y1 = row * CELL_SIZE, (row + 1) * CELL_SIZE
            for col in range(GRID_N):
                x0, x1 = col * CELL_SIZE, (col + 1) * CELL_SIZE
                cell_id = f"r{row}c{col}"
                cell_area = float(CELL_SIZE * CELL_SIZE)

                scene_scores: list[tuple[str, int]] = []
                for idx, masks in enumerate(per_scene_masks):
                    sid = all_scene_ids[idx]
                    rel = 0
                    if query == "newly built structures near a river":
                        m = masks["new_constructions"][y0:y1, x0:x1] & near_river[y0:y1, x0:x1]
                        frac = float(np.count_nonzero(m)) / cell_area
                        if frac >= 0.010:
                            rel = 2
                        elif frac >= 0.002:
                            rel = 1
                    elif query == "large vehicle concentrations on open ground":
                        m = masks["vehicles"][y0:y1, x0:x1]
                        frac = float(np.count_nonzero(m)) / cell_area
                        if frac >= 0.012:
                            rel = 2
                        elif frac >= 0.004:
                            rel = 1
                    elif query == "water bodies":
                        m = masks["water"][y0:y1, x0:x1]
                        frac = float(np.count_nonzero(m)) / cell_area
                        if frac >= 0.12:
                            rel = 2
                        elif frac >= 0.03:
                            rel = 1
                    elif query == "dense forest":
                        m = masks["forest"][y0:y1, x0:x1]
                        frac = float(np.count_nonzero(m)) / cell_area
                        if frac >= 0.25:
                            rel = 2
                        elif frac >= 0.08:
                            rel = 1
                    elif query == "road network":
                        m = masks["road"][y0:y1, x0:x1]
                        frac = float(np.count_nonzero(m)) / cell_area
                        if frac >= 0.035:
                            rel = 2
                        elif frac >= 0.012:
                            rel = 1
                    elif query == "farmland":
                        m = masks["farmland"][y0:y1, x0:x1]
                        frac = float(np.count_nonzero(m)) / cell_area
                        if frac >= 0.25:
                            rel = 2
                        elif frac >= 0.08:
                            rel = 1

                    if rel > 0:
                        scene_scores.append((sid, rel))

                if scene_scores:
                    max_rel = max(r for _, r in scene_scores)
                    cell_entries.append(
                        {
                            "cell_id": cell_id,
                            "relevance": max_rel,
                            "scene_ids": [sid for sid, _ in scene_scores],
                            "per_scene_relevance": {sid: r for sid, r in scene_scores},
                        }
                    )

        queries_out.append({"query": query, "relevant_cells": cell_entries})

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": DATASET_LABEL,
        "derived_from": "generated_pixel_masks",
        "queries": queries_out,
    }


def build_ground_truth_docs(
    per_scene_masks: list[dict[str, np.ndarray]],
    river_mask: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Build changes.json, no_change_cases.json, retrieval_relevance.json, splits.json."""
    changes_list = []
    for chg in CHANGE_SPECS:
        changes_list.append(
            {
                "id": chg.id,
                "type": chg.change_type,
                "cells": pixel_bbox_to_cells(chg.pixel_bbox),
                "pixel_bbox": list(chg.pixel_bbox),
                "geo_bbox": pixel_bbox_to_geo_bbox(chg.pixel_bbox),
                "onset_acquisition": chg.onset_acquisition,
                "first_visible_acquisition": chg.first_visible_acquisition,
                "onset_scene_id": ACQUISITIONS[chg.onset_acquisition]["scene_id"],
                "first_visible_scene_id": ACQUISITIONS[chg.first_visible_acquisition]["scene_id"],
                "expected_report": chg.expected_report,
                "reason": chg.reason,
                "split": chg.split,
            }
        )

    no_change_list = []
    for conf in CONFOUNDER_SPECS:
        no_change_list.append(
            {
                "id": conf.id,
                "confounder_type": conf.confounder_type,
                "cells": pixel_bbox_to_cells(conf.pixel_bbox),
                "scene_ids": [ACQUISITIONS[i]["scene_id"] for i in conf.scene_indices],
                "pixel_bbox": list(conf.pixel_bbox),
                "geo_bbox": pixel_bbox_to_geo_bbox(conf.pixel_bbox),
                "expected_report": False,
                "split": conf.split,
            }
        )

    splits_buckets: dict[str, dict[str, list[str]]] = {
        "train": {"changes": [], "no_change_cases": []},
        "val": {"changes": [], "no_change_cases": []},
        "test": {"changes": [], "no_change_cases": []},
    }
    case_to_split: dict[str, str] = {}
    for chg in changes_list:
        splits_buckets[chg["split"]]["changes"].append(chg["id"])
        case_to_split[chg["id"]] = chg["split"]
    for nc in no_change_list:
        splits_buckets[nc["split"]]["no_change_cases"].append(nc["id"])
        case_to_split[nc["id"]] = nc["split"]

    counts = {
        split: {
            "changes": len(buckets["changes"]),
            "no_change_cases": len(buckets["no_change_cases"]),
            "total": len(buckets["changes"]) + len(buckets["no_change_cases"]),
        }
        for split, buckets in splits_buckets.items()
    }

    return {
        "changes": {
            "schema_version": SCHEMA_VERSION,
            "dataset": DATASET_LABEL,
            "grid": {"rows": GRID_N, "cols": GRID_N, "cell_size_px": CELL_SIZE},
            "cases": changes_list,
        },
        "no_change_cases": {
            "schema_version": SCHEMA_VERSION,
            "dataset": DATASET_LABEL,
            "cases": no_change_list,
        },
        "retrieval_relevance": compute_retrieval_relevance(per_scene_masks, river_mask),
        "splits": {
            "schema_version": SCHEMA_VERSION,
            "dataset": DATASET_LABEL,
            "note": "Threshold must be tuned on val only and reported on test.",
            "counts": counts,
            "splits": splits_buckets,
            "case_to_split": case_to_split,
        },
    }


def write_data_readme(out_dir: Path, seed: int) -> None:
    content = f"""# TerraLens Synthetic Demo Archive

**Dataset label:** `{DATASET_LABEL}`  
**Generator seed:** `{seed}`  
**Geometry:** `1024 x 1024` px, `6.0 m/px`, `EPSG:32643`, top-left `(500000.0, 3000000.0)`  
**Bands:** 4-band `uint16` GeoTIFF (`Red`, `Green`, `Blue`, `NIR`), tiled (`256x256`), deflate-compressed.

## Contents

- `scenes/` — 8 multi-temporal GeoTIFF scenes (`scene_001`..`scene_008`) alternating `SensorA` and `SensorB`, plus `manifest.json` with SHA-256 digests and sensor parameters.
- `ground_truth/` — `changes.json`, `no_change_cases.json`, `retrieval_relevance.json`, and `splits.json` (`train`/`val`/`test`).
- `previews/` — 8 per-scene RGB percentile-stretched montages with 4x4 cell grids and bounding-box overlays (green = true change, orange = confounder), plus `timeline_overview.png`.
"""
    (out_dir / "README.md").write_text(content, encoding="utf-8")


def expected_output_paths(out_dir: Path) -> list[Path]:
    paths: list[Path] = [
        out_dir / "README.md",
        out_dir / "scenes" / "manifest.json",
        out_dir / "ground_truth" / "changes.json",
        out_dir / "ground_truth" / "no_change_cases.json",
        out_dir / "ground_truth" / "retrieval_relevance.json",
        out_dir / "ground_truth" / "splits.json",
        out_dir / "previews" / "timeline_overview.png",
    ]
    for acq in ACQUISITIONS:
        stem = f"{acq['scene_id']}_{acq['sensor']}_{acq['date']}"
        paths.append(out_dir / "scenes" / f"{stem}.tif")
        paths.append(out_dir / "previews" / f"{stem}.png")
    return paths


def generate_archive(out_dir: Path, seed: int = 42, force: bool = False) -> dict[str, Any]:
    """Generate the complete Synthetic demo archive into out_dir."""
    t0 = time.perf_counter()
    existing = [p for p in expected_output_paths(out_dir) if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite {len(existing)} existing archive files in {out_dir}. "
            "Pass --force to regenerate."
        )

    base_rng = np.random.default_rng(seed)
    masks = build_base_masks(base_rng)

    scenes_dir = out_dir / "scenes"
    gt_dir = out_dir / "ground_truth"
    previews_dir = out_dir / "previews"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_scenes: list[dict[str, Any]] = []
    per_scene_masks: list[dict[str, np.ndarray]] = []
    preview_images: list[Image.Image] = []

    for acq in ACQUISITIONS:
        stem = f"{acq['scene_id']}_{acq['sensor']}_{acq['date']}"
        tif_path = scenes_dir / f"{stem}.tif"
        prev_path = previews_dir / f"{stem}.png"

        data, state_masks = render_scene(acq, masks, seed)
        sha256 = write_geotiff(tif_path, data, acq, seed)
        prev_img = render_scene_preview(data, acq, prev_path)

        per_scene_masks.append(state_masks)
        preview_images.append(prev_img)

        sp = SENSOR_PARAMS[acq["sensor"]]
        manifest_scenes.append(
            {
                "id": acq["scene_id"],
                "index": acq["idx"],
                "path": tif_path.relative_to(out_dir).as_posix(),
                "datetime": acq["dt"],
                "sensor": acq["sensor"],
                "sha256": sha256,
                "gain": sp["gain"],
                "offset": sp["offset"],
                "nir_response_scale": sp["nir_response_scale"],
            }
        )

    build_timeline_overview(preview_images, previews_dir / "timeline_overview.png")

    manifest_doc = {
        "schema_version": SCHEMA_VERSION,
        "dataset": DATASET_LABEL,
        "seed": seed,
        "crs": f"EPSG:{EPSG_CODE}",
        "pixel_size_m": PIXEL_SIZE_M,
        "origin_top_left": [ORIGIN_X, ORIGIN_Y],
        "dimensions_px": [IMG_SIZE, IMG_SIZE],
        "bands": ["Red", "Green", "Blue", "NIR"],
        "scenes": manifest_scenes,
    }
    (scenes_dir / "manifest.json").write_text(
        json.dumps(manifest_doc, indent=2), encoding="utf-8"
    )

    gt_docs = build_ground_truth_docs(per_scene_masks, masks["river"])
    for name, doc in gt_docs.items():
        (gt_dir / f"{name}.json").write_text(
            json.dumps(doc, indent=2), encoding="utf-8"
        )

    write_data_readme(out_dir, seed)

    elapsed_s = round(time.perf_counter() - t0, 2)
    total_bytes = sum(
        p.stat().st_size for p in expected_output_paths(out_dir) if p.exists()
    )
    return {
        "out_dir": str(out_dir),
        "seed": seed,
        "scenes": len(manifest_scenes),
        "changes": len(gt_docs["changes"]["cases"]),
        "no_change_cases": len(gt_docs["no_change_cases"]["cases"]),
        "splits": gt_docs["splits"]["counts"],
        "total_bytes": total_bytes,
        "elapsed_seconds": elapsed_s,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TerraLens Synthetic demo archive with ground truth."
    )
    parser.add_argument("--out", type=Path, default=Path("data"), help="Output directory (default: data)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing generated files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = generate_archive(args.out, seed=args.seed, force=args.force)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
