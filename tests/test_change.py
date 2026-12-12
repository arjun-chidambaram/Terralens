"""Unit and integration tests for TerraLens Part 4 change analysis engine."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy.ndimage import shift as ndi_shift

from backend.change import (
    ChangeAnalysisConfig,
    analyze_timeseries,
    preprocess_scenes,
    run_change_analysis,
)
from backend.change.evidence import CellObservation
from backend.change.temporal import SUPPRESSION_PRIORITY, _classify_change, _resolve_suppression_reasons
from backend.config import CHANGE_THRESHOLD_PATH, DATA_DIR, get_db_path
from backend.ingest import HandcraftedEmbedder, run_ingestion
from backend.ingest.reader import SceneData, read_scene
from backend.main import create_app


def _make_scene_array(
    *,
    seed: int = 1,
    sensor: str = "SensorA",
    month: int = 1,
    shift_xy: tuple[float, float] = (0.0, 0.0),
    add_construction: bool = False,
    add_cloud_on_construction: bool = False,
    add_snow_patch: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = 256
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # Textured bare soil base + vegetated quadrant (top-right) that cycles seasonally
    tex = rng.normal(0.0, 60.0, size=(size, size)).astype(np.float32)
    arr = np.zeros((4, size, size), dtype=np.float32)
    arr[0] = 2700.0 + tex + 180.0 * np.sin(xx / 24.0)
    arr[1] = 2380.0 + tex + 150.0 * np.sin(xx / 24.0)
    arr[2] = 1900.0 + tex + 120.0 * np.sin(xx / 24.0)
    arr[3] = 2950.0 + tex + 160.0 * np.sin(xx / 24.0)

    # Seasonal vegetation in bottom-left quadrant (y: 128..256, x: 0..128)
    season = {1: 0.0, 4: 0.5, 7: 1.0, 10: 0.6}[month]
    arr[0, 140:240, 20:110] = 1600.0 - 700.0 * season
    arr[1, 140:240, 20:110] = 1650.0 + 350.0 * season
    arr[2, 140:240, 20:110] = 1250.0 - 300.0 * season
    arr[3, 140:240, 20:110] = 2400.0 + 2100.0 * season

    # Add structural construction in top-left quadrant (y: 30..100, x: 30..100)
    if add_construction:
        arr[0, 30:100, 30:100] = 3550.0
        arr[1, 30:100, 30:100] = 3400.0
        arr[2, 30:100, 30:100] = 3280.0
        arr[3, 30:100, 30:100] = 2050.0

    # Cloud covering the top-left construction patch
    if add_cloud_on_construction:
        arr[:, 15:115, 15:115] = 8900.0

    # Transient snow-like bright patch in bottom-right
    if add_snow_patch:
        arr[0, 150:220, 150:220] = 7600.0
        arr[1, 150:220, 150:220] = 8100.0
        arr[2, 150:220, 150:220] = 8600.0
        arr[3, 150:220, 150:220] = 6800.0

    if sensor == "SensorB":
        gains = [0.95, 1.03, 1.04, 0.92]
        offsets = [80.0, 90.0, 100.0, 70.0]
        for b in range(4):
            arr[b] = arr[b] * gains[b] + offsets[b]

    dx, dy = shift_xy
    if dx != 0.0 or dy != 0.0:
        for b in range(4):
            arr[b] = ndi_shift(arr[b], shift=(dy, dx), order=1, mode="nearest")

    return np.clip(np.rint(arr), 0, 10000).astype(np.uint16)


def _write_mini_tif(
    path: Path,
    arr: np.ndarray,
    *,
    scene_id: str,
    sensor: str,
    dt: str,
) -> SceneData:
    profile = {
        "driver": "GTiff",
        "height": arr.shape[1],
        "width": arr.shape[2],
        "count": 4,
        "dtype": rasterio.uint16,
        "crs": CRS.from_epsg(32643),
        "transform": from_origin(500000.0, 3000000.0, 6.0, 6.0),
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        dst.update_tags(
            ACQUISITION_DATETIME=dt,
            SENSOR=sensor,
            SCENE_ID=scene_id,
            DATASET="Synthetic demo archive",
        )
    return read_scene(path)


def test_registration_and_normalization_steps(tmp_path: Path) -> None:
    arr0 = _make_scene_array(seed=10, sensor="SensorA", month=1)
    arr1 = _make_scene_array(seed=11, sensor="SensorB", month=1, shift_xy=(2.0, -1.0))

    sc0 = _write_mini_tif(
        tmp_path / "s0.tif", arr0, scene_id="s0", sensor="SensorA", dt="2023-01-15T05:30:00Z"
    )
    sc1 = _write_mini_tif(
        tmp_path / "s1.tif", arr1, scene_id="s1", sensor="SensorB", dt="2023-04-15T05:30:00Z"
    )

    cfg_on = ChangeAnalysisConfig(enable_registration=True, enable_normalization=True)
    pp_on = preprocess_scenes([sc0, sc1], cfg_on)
    assert pp_on[1].residual_shift_px < 0.25
    # After normalization, SensorB band means match SensorA closely
    assert abs(float(pp_on[1].array_norm[3].mean() - pp_on[0].array_norm[3].mean())) < 0.02

    cfg_no_reg = ChangeAnalysisConfig(enable_registration=False, enable_normalization=True)
    pp_no_reg = preprocess_scenes([sc0, sc1], cfg_no_reg)
    assert pp_no_reg[1].residual_shift_px > 1.8

    cfg_no_norm = ChangeAnalysisConfig(enable_registration=True, enable_normalization=False)
    pp_no_norm = preprocess_scenes([sc0, sc1], cfg_no_norm)
    assert abs(float(pp_no_norm[1].array_norm[3].mean() - pp_no_norm[0].array_norm[3].mean())) > 0.01


def test_quality_masks_persistence_cloud_delay_and_toggles(tmp_path: Path) -> None:
    # Build 6-scene mini-series in a 256x256 (1-cell r0c0) window:
    # s0: baseline
    # s1: construction starts UNDER CLOUD (first_visible should NOT be s1!)
    # s2: construction visible (first_visible = s2)
    # s3: construction persists + snow-like patch in another quadrant
    # s4: construction persists
    # s5: construction persists
    specs = [
        ("s0", "SensorA", "2023-01-15T05:30:00Z", 1, (0.0, 0.0), False, False, False),
        ("s1", "SensorB", "2023-04-15T05:30:00Z", 4, (1.0, -1.0), True, True, False),
        ("s2", "SensorA", "2023-07-15T05:30:00Z", 7, (0.0, 0.0), True, False, False),
        ("s3", "SensorB", "2023-10-15T05:30:00Z", 10, (-1.0, 1.0), True, False, True),
        ("s4", "SensorA", "2024-01-15T05:30:00Z", 1, (0.0, 0.0), True, False, False),
        ("s5", "SensorB", "2024-04-15T05:30:00Z", 4, (0.0, 0.0), True, False, False),
    ]
    scenes = [
        _write_mini_tif(
            tmp_path / f"{sid}.tif",
            _make_scene_array(
                seed=20 + i,
                sensor=sensor,
                month=month,
                shift_xy=sh,
                add_construction=c,
                add_cloud_on_construction=cld,
                add_snow_patch=snw,
            ),
            scene_id=sid,
            sensor=sensor,
            dt=dt,
        )
        for i, (sid, sensor, dt, month, sh, c, cld, snw) in enumerate(specs)
    ]

    emb = HandcraftedEmbedder()
    cfg = ChangeAnalysisConfig(confidence_threshold=0.35)
    pp = preprocess_scenes(scenes, cfg)
    # Quality masks catch cloud on s1 and snow patch on s3
    assert float(pp[1].cloud_mask.mean()) > 0.12
    assert float(pp[3].snow_mask.mean()) > 0.05

    cands = analyze_timeseries(pp, emb, cfg, cells_filter=[(0, 0)])
    assert len(cands) == 1
    c0 = cands[0]
    assert c0.status == "pending"
    assert c0.change_type == "construction"
    # Cloud occluded s1 -> first_visible must be s2 (index 2, 2023-07-15)
    assert c0.scene_after_id == "s2"
    assert c0.after_date == "2023-07-15T05:30:00Z"
    assert c0.scene_before_id == "s0"

    # Toggle test 1: disabling quality masks treats cloudy s1 as visible (changes output!)
    cfg_no_masks = ChangeAnalysisConfig(enable_quality_masks=False, confidence_threshold=0.35)
    cands_no_masks = analyze_timeseries(
        preprocess_scenes(scenes, cfg_no_masks), emb, cfg_no_masks, cells_filter=[(0, 0)]
    )
    assert cands_no_masks[0].scene_after_id == "s1"

    # Toggle test 2: late_change (only in final scene s5) suppressed with persistence ON, reported with persistence OFF
    late_scenes = scenes[:5] + [
        _write_mini_tif(
            tmp_path / "s5_late.tif",
            _make_scene_array(seed=99, sensor="SensorB", month=4, add_construction=True),
            scene_id="s5_late",
            sensor="SensorB",
            dt="2024-04-15T05:30:00Z",
        )
    ]
    # Use clear baseline s0..s4 without construction, construction only on s5_late
    only_late = [
        _write_mini_tif(
            tmp_path / f"clean_{i}.tif",
            _make_scene_array(
                seed=30 + i,
                sensor="SensorA" if i % 2 == 0 else "SensorB",
                month=[1, 4, 7, 10, 1, 4][i],
                add_construction=(i == 5),
            ),
            scene_id=f"clean_{i}",
            sensor="SensorA" if i % 2 == 0 else "SensorB",
            dt=specs[i][2],
        )
        for i in range(6)
    ]
    c_pers_on = analyze_timeseries(
        preprocess_scenes(only_late, cfg), emb, cfg, cells_filter=[(0, 0)]
    )
    assert c_pers_on[0].status == "suppressed"
    assert c_pers_on[0].suppression_reason == "insufficient_persistence"

    cfg_pers_off = ChangeAnalysisConfig(enable_persistence=False, confidence_threshold=0.35)
    c_pers_off = analyze_timeseries(
        preprocess_scenes(only_late, cfg_pers_off), emb, cfg_pers_off, cells_filter=[(0, 0)]
    )
    assert c_pers_off[0].status == "pending"

    # Toggle test 3: seasonal_suppression toggle changes seasonal output
    seasonal_only = [
        _write_mini_tif(
            tmp_path / f"seas_{i}.tif",
            _make_scene_array(seed=40 + i, sensor="SensorA", month=[1, 4, 7, 10, 1][i]),
            scene_id=f"seas_{i}",
            sensor="SensorA",
            dt=specs[i][2],
        )
        for i in range(5)
    ]
    cfg_seas_on = ChangeAnalysisConfig(enable_seasonal_suppression=True)
    cfg_seas_off = ChangeAnalysisConfig(enable_seasonal_suppression=False)
    res_seas_on = analyze_timeseries(
        preprocess_scenes(seasonal_only, cfg_seas_on), emb, cfg_seas_on, cells_filter=[(0, 0)]
    )
    res_seas_off = analyze_timeseries(
        preprocess_scenes(seasonal_only, cfg_seas_off), emb, cfg_seas_off, cells_filter=[(0, 0)]
    )
    assert all(c.status == "suppressed" for c in res_seas_on)
    assert [c.explanation["processing_steps"] for c in res_seas_on] != [
        c.explanation["processing_steps"] for c in res_seas_off
    ]


def test_change_endpoints_and_media_serving(tmp_path: Path) -> None:
    scenes_dir = tmp_path / "scenes"
    db_path = tmp_path / "terralens.db"
    thumbs_dir = tmp_path / "thumbs"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    media_dir = tmp_path / "change_media"
    thr_path = models_dir / "change_threshold.json"
    models_dir.mkdir()
    thr_path.write_text(json.dumps({"confidence_threshold": 0.35}), encoding="utf-8")

    dts = [
        "2023-01-15T05:30:00Z",
        "2023-04-15T05:30:00Z",
        "2023-07-15T05:30:00Z",
        "2023-10-15T05:30:00Z",
    ]
    for i, dt in enumerate(dts):
        _write_mini_tif(
            scenes_dir / f"s{i}.tif",
            _make_scene_array(
                seed=50 + i,
                sensor="SensorA" if i % 2 == 0 else "SensorB",
                month=[1, 4, 7, 10][i],
                add_construction=(i >= 1),
            ),
            scene_id=f"s{i}",
            sensor="SensorA" if i % 2 == 0 else "SensorB",
            dt=dt,
        )

    run_ingestion(
        scenes_dir=scenes_dir,
        db_path=db_path,
        thumbnails_dir=thumbs_dir,
        index_dir=index_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        rebuild=True,
    )

    app = create_app(
        db_path=db_path,
        frontend_dist_dir=tmp_path / "no_dist",
        models_dir=models_dir,
        index_dir=index_dir,
        thumbnails_dir=thumbs_dir,
        change_media_dir=media_dir,
        change_threshold_path=thr_path,
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app) as client:
        analyze_resp = client.post(
            "/change/analyze",
            json={"bbox": [500000.0, 2998464.0, 501536.0, 3000000.0]},
        )
        assert analyze_resp.status_code == 200
        adata = analyze_resp.json()
        assert adata["reported_count"] == 1
        assert adata["cached"] is False

        # Second identical call hits cache and returns near-instantly with identical results
        cached_resp = client.post(
            "/change/analyze",
            json={"bbox": [500000.0, 2998464.0, 501536.0, 3000000.0]},
        )
        assert cached_resp.status_code == 200
        cdata = cached_resp.json()
        assert cdata["cached"] is True
        assert cdata["candidates"] == adata["candidates"]
        assert cdata["latency_ms"] < adata["latency_ms"]

        # Changing date window or config misses the cache
        diff_cfg_resp = client.post(
            "/change/analyze",
            json={
                "bbox": [500000.0, 2998464.0, 501536.0, 3000000.0],
                "enable_seasonal_suppression": False,
            },
        )
        assert diff_cfg_resp.status_code == 200
        assert diff_cfg_resp.json()["cached"] is False

        # Calling original params again restores SQLite & hits cache cleanly
        rehit_resp = client.post(
            "/change/analyze",
            json={"bbox": [500000.0, 2998464.0, 501536.0, 3000000.0]},
        )
        assert rehit_resp.status_code == 200
        assert rehit_resp.json()["cached"] is True

        list_resp = client.get("/change/candidates")
        assert list_resp.status_code == 200
        cands = list_resp.json()["candidates"]
        assert len(cands) == 1
        cid = cands[0]["id"]

        detail_resp = client.get(f"/change/candidates/{cid}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert "signals_used" in detail["explanation"]
        assert "confounders_suppressed" in detail["explanation"]
        assert "processing_steps" in detail["explanation"]

        for url_key in ("before_image_url", "after_image_url", "mask_overlay_url"):
            img_resp = client.get(detail[url_key])
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"] == "image/png"

        assert client.get("/change/candidates/missing-id").status_code == 404


def test_real_archive_change_detection_and_val_threshold() -> None:
    """Verify change analysis on the Part 1 synthetic archive using the VAL-only threshold."""
    if not get_db_path().is_file() or not CHANGE_THRESHOLD_PATH.is_file():
        pytest.skip("Real archive DB or VAL threshold not present")

    gt_dir = DATA_DIR / "ground_truth"
    changes_gt = json.loads((gt_dir / "changes.json").read_text(encoding="utf-8"))["cases"]
    no_change_gt = json.loads((gt_dir / "no_change_cases.json").read_text(encoding="utf-8"))["cases"]

    app = create_app(network_checker=lambda: {"status": "OFFLINE"})
    with TestClient(app) as client:
        resp = client.post("/change/analyze")
        assert resp.status_code == 200
        cands = resp.json()["candidates"]

        reported = [c for c in cands if c["status"] == "pending"]
        suppressed = [c for c in cands if c["status"] == "suppressed"]

        reported_cells = {c["cell_id"]: c for c in reported}
        suppressed_cells = {c["cell_id"]: c for c in suppressed}

        # All 8 expected_report=True changes are found
        expected_true = [c for c in changes_gt if c["expected_report"]]
        for chg in expected_true:
            assert any(cell in reported_cells for cell in chg["cells"]), f"Missed {chg['id']}"

        # Cloud-hidden chg_002 reports later first_visible date (2023-10-15, not 2023-07-15)
        chg_002_det = reported_cells["r2c1"]
        assert chg_002_det["after_date"] == "2023-10-15T05:30:00Z"
        assert chg_002_det["before_date"] == "2023-04-15T05:30:00Z"

        # Late change chg_009 (r3c3) is suppressed with insufficient_persistence
        assert "r3c3" not in reported_cells
        assert suppressed_cells["r3c3"]["suppression_reason"] == "insufficient_persistence"

        # Pure no-change cells (no overlapping true change) are not falsely reported
        true_cells = {cell for chg in expected_true for cell in chg["cells"]}
        for nc in no_change_gt:
            pure_nc_cells = [cell for cell in nc["cells"] if cell not in true_cells]
            for cell in pure_nc_cells:
                assert cell not in reported_cells, f"False alarm on {nc['id']} in {cell}"


def test_suppression_reason_priority(tmp_path: Path) -> None:
    """Verify dominant confounder priority order and full matching reason storage."""
    assert SUPPRESSION_PRIORITY == (
        "cloud/shadow",
        "haze",
        "snow_like_bright_patch",
        "registration",
        "sensor",
        "seasonal",
        "insufficient_persistence",
    )

    # Full cascade test across every priority tier down to below_threshold
    all_true = {r: True for r in SUPPRESSION_PRIORITY}
    assert _resolve_suppression_reasons(all_true) == list(SUPPRESSION_PRIORITY)

    remaining = dict(all_true)
    for expected in SUPPRESSION_PRIORITY:
        resolved = _resolve_suppression_reasons(remaining)
        assert resolved[0] == expected
        remaining[expected] = False
    assert _resolve_suppression_reasons(remaining) == ["below_threshold"]

    # End-to-end check on a scene series with overlapping cloud, snow patch, and seasonal veg
    specs = [
        ("p0", "SensorA", "2023-01-15T05:30:00Z", 1, False, False),
        ("p1", "SensorB", "2023-04-15T05:30:00Z", 4, True, True),
        ("p2", "SensorA", "2023-07-15T05:30:00Z", 7, False, False),
    ]
    scenes = [
        _write_mini_tif(
            tmp_path / f"{sid}.tif",
            _make_scene_array(
                seed=70 + i,
                sensor=sensor,
                month=month,
                add_cloud_on_construction=cld,
                add_snow_patch=snw,
            ),
            scene_id=sid,
            sensor=sensor,
            dt=dt,
        )
        for i, (sid, sensor, dt, month, cld, snw) in enumerate(specs)
    ]
    cfg = ChangeAnalysisConfig(confidence_threshold=0.35)
    cands = analyze_timeseries(
        preprocess_scenes(scenes, cfg), HandcraftedEmbedder(), cfg, cells_filter=[(0, 0)]
    )
    assert len(cands) == 1
    cand = cands[0]
    assert cand.status == "suppressed"
    assert cand.suppression_reason == "cloud/shadow"
    reasons = cand.explanation["matching_suppression_reasons"]
    assert reasons[0] == "cloud/shadow"
    assert "snow_like_bright_patch" in reasons
    assert "seasonal" in reasons


def test_water_classification_small_brightness_delta(tmp_path: Path) -> None:
    """Verify water_extent_variation matches clear NDWI shift even with small brightness change."""
    obs = CellObservation(
        scene_idx=1,
        scene_id="s1",
        captured_at="2023-04-15T05:30:00Z",
        sensor="SensorB",
        cell_id="r0c0",
        valid_fraction=1.0,
        cloud_fraction=0.0,
        shadow_fraction=0.0,
        haze_fraction=0.0,
        snow_fraction=0.0,
        residual_shift_px=0.0,
        change_mask=np.ones((256, 256), dtype=bool),
        blob_area_px=3000,
        local_bbox=(20, 20, 90, 90),
        fused_score=0.62,
        embedding_dist=0.18,
        mean_d_ndvi=-0.16,
        mean_d_ndwi=0.31,
        mean_d_bright=-0.02,  # small brightness change (previously fell into 'other')
        mean_d_built=0.12,
        mean_d_red=-0.03,
        mean_d_nir=-0.06,  # < 0.08
        before_mean_ndvi=0.14,
        after_mean_bright=0.15,  # >= 0.12
        after_mean_ndvi=-0.02,
        aspect_ratio=1.2,
        perimeter_complexity=1.3,
        vegetation_only_ratio=0.18,
    )
    assert _classify_change(obs) == "water_extent_variation"

    # End-to-end mini time-series where shallow water replaces damp dark soil (small d_bright)
    dts = [
        "2023-01-15T05:30:00Z",
        "2023-04-15T05:30:00Z",
        "2023-07-15T05:30:00Z",
        "2023-10-15T05:30:00Z",
    ]
    scenes = []
    for i, dt in enumerate(dts):
        arr = _make_scene_array(
            seed=90 + i,
            sensor="SensorA" if i % 2 == 0 else "SensorB",
            month=[1, 4, 7, 10][i],
        ).astype(np.float32)
        # Damp dark reference substrate around [30:110, 30:110] (brightness ~ 0.14)
        arr[0, 30:110, 30:110] = 1500.0
        arr[1, 30:110, 30:110] = 1450.0
        arr[2, 30:110, 30:110] = 1250.0
        arr[3, 30:110, 30:110] = 1600.0
        if i >= 1:
            # Shallow turbid water: strong positive NDWI jump with small brightness delta (-0.015)
            arr[0, 30:110, 30:110] = 1050.0
            arr[1, 30:110, 30:110] = 1550.0
            arr[2, 30:110, 30:110] = 1150.0
            arr[3, 30:110, 30:110] = 650.0
        scenes.append(
            _write_mini_tif(
                tmp_path / f"w{i}.tif",
                np.clip(np.rint(arr), 0, 10000).astype(np.uint16),
                scene_id=f"w{i}",
                sensor="SensorA" if i % 2 == 0 else "SensorB",
                dt=dt,
            )
        )

    cfg = ChangeAnalysisConfig(confidence_threshold=0.35, enable_normalization=False)
    cands = analyze_timeseries(
        preprocess_scenes(scenes, cfg), HandcraftedEmbedder(), cfg, cells_filter=[(0, 0)]
    )
    assert len(cands) == 1
    assert cands[0].status == "pending"
    assert cands[0].change_type == "water_extent_variation"


def test_change_scenes_and_async_job_progress(tmp_path: Path) -> None:
    """Verify GET /change/scenes and async POST /change/analyze?async=true + GET /change/jobs/{id}."""
    scenes_dir = tmp_path / "scenes"
    db_path = tmp_path / "terralens.db"
    thumbs_dir = tmp_path / "thumbs"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    media_dir = tmp_path / "change_media"
    thr_path = models_dir / "change_threshold.json"
    models_dir.mkdir()
    thr_path.write_text(json.dumps({"confidence_threshold": 0.35}), encoding="utf-8")

    dts = [
        "2023-01-15T05:30:00Z",
        "2023-04-15T05:30:00Z",
        "2023-07-15T05:30:00Z",
        "2023-10-15T05:30:00Z",
        "2024-01-15T05:30:00Z",
    ]
    for i, dt in enumerate(dts):
        _write_mini_tif(
            scenes_dir / f"s{i}.tif",
            _make_scene_array(
                seed=60 + i,
                sensor="SensorA" if i % 2 == 0 else "SensorB",
                month=[1, 4, 7, 10, 1][i],
                add_construction=(i >= 1),
                add_cloud_on_construction=(i == 1),
            ),
            scene_id=f"s{i}",
            sensor="SensorA" if i % 2 == 0 else "SensorB",
            dt=dt,
        )

    run_ingestion(
        scenes_dir=scenes_dir,
        db_path=db_path,
        thumbnails_dir=thumbs_dir,
        index_dir=index_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        rebuild=True,
    )

    app = create_app(
        db_path=db_path,
        frontend_dist_dir=tmp_path / "no_dist",
        models_dir=models_dir,
        index_dir=index_dir,
        thumbnails_dir=thumbs_dir,
        change_media_dir=media_dir,
        change_threshold_path=thr_path,
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app) as client:
        scenes_resp = client.get("/change/scenes")
        assert scenes_resp.status_code == 200
        sdata = scenes_resp.json()
        assert sdata["count"] == 5
        assert [s["scene_id"] for s in sdata["scenes"]] == ["s0", "s1", "s2", "s3", "s4"]
        assert [s["date"] for s in sdata["scenes"]] == dts
        assert sdata["scenes"][1]["cloud_fraction"] > 0.05

        start_resp = client.post(
            "/change/analyze?async=true",
            json={"bbox": [500000.0, 2998464.0, 501536.0, 3000000.0]},
        )
        assert start_resp.status_code == 202
        job_id = start_resp.json()["job_id"]

        seen_stages: list[str] = []
        final_job = None
        for _ in range(80):
            jr = client.get(f"/change/jobs/{job_id}")
            assert jr.status_code == 200
            jdata = jr.json()
            seen_stages.append(jdata["stage"])
            if jdata["status"] in ("completed", "failed"):
                final_job = jdata
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["status"] == "completed"
        assert final_job["percent"] == 100
        assert final_job["result"]["reported_count"] == 1
        assert final_job["result"]["cached"] is False
        assert any(
            st in ("queued", "loading", "co_registration", "normalisation", "masks", "evidence", "persistence", "rendering", "completed")
            for st in seen_stages
        )

        # Second async call for same parameters completes via cache
        cached_job_resp = client.post(
            "/change/analyze?async=true",
            json={"bbox": [500000.0, 2998464.0, 501536.0, 3000000.0]},
        )
        assert cached_job_resp.status_code == 202
        cid2 = cached_job_resp.json()["job_id"]
        done2 = None
        for _ in range(40):
            jr2 = client.get(f"/change/jobs/{cid2}").json()
            if jr2["status"] == "completed":
                done2 = jr2
                break
            time.sleep(0.02)
        assert done2 is not None
        assert done2["cached"] is True
        assert done2["result"]["cached"] is True

        assert client.get("/change/jobs/nonexistent-job").status_code == 404
