"""Tests for TerraLens Part 2 ingestion, tiling, 3-tier embedder, and FAISS HNSW index."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from backend.db import get_connection
from backend.ingest import (
    TIER_A,
    TIER_B,
    TIER_C,
    HandcraftedEmbedder,
    TierMismatchError,
    VectorIndex,
    compute_tile_windows,
    match_part1_cells,
    run_ingestion,
    select_embedder,
)
from backend.ingest.tiler import (
    compute_geo_bounds_and_footprint,
    compute_valid_and_cloud_fractions,
)
from backend.main import create_app


def _write_test_scene(
    path: Path,
    *,
    scene_id: str,
    sensor: str,
    dt: str,
    kind: str = "forest",
    size: int = 512,
    with_cloud_quadrant: bool = False,
) -> None:
    arr = np.zeros((4, size, size), dtype=np.uint16)
    if kind == "forest":
        arr[0] = 550
        arr[1] = 1250
        arr[2] = 520
        arr[3] = 4800
    elif kind == "water":
        arr[0] = 400
        arr[1] = 680
        arr[2] = 860
        arr[3] = 220
    elif kind == "buildings":
        arr[0] = 3400
        arr[1] = 3250
        arr[2] = 3100
        arr[3] = 2100

    if with_cloud_quadrant:
        arr[:, 0 : size // 2, 0 : size // 2] = 8800

    transform = from_origin(500000.0, 3000000.0, 6.0, 6.0)
    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 4,
        "dtype": rasterio.uint16,
        "crs": CRS.from_epsg(32643),
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        for idx, desc in enumerate(["Red", "Green", "Blue", "NIR"], start=1):
            dst.set_band_description(idx, desc)
        dst.update_tags(
            ACQUISITION_DATETIME=dt,
            SENSOR=sensor,
            SCENE_ID=scene_id,
            DATASET="Synthetic demo archive",
        )


def test_tiling_bounds_and_cell_mapping() -> None:
    windows = compute_tile_windows(1024, 1024, tile_size=256, overlap=32)
    assert len(windows) == 25  # 5 x 5
    for _, _, x0, y0, x1, y1 in windows:
        assert (x1 - x0) == 256
        assert (y1 - y0) == 256
        assert 0 <= x0 < x1 <= 1024
        assert 0 <= y0 < y1 <= 1024

    # Overlap check between col 0 and col 1
    assert windows[0][4] - windows[1][2] == 32

    assert match_part1_cells(0, 0, 256, 256) == ("r0c0", ["r0c0"])
    primary, all_cells = match_part1_cells(224, 224, 480, 480)
    assert primary == "r1c1"
    assert all_cells == ["r0c0", "r0c1", "r1c0", "r1c1"]
    assert match_part1_cells(768, 768, 1024, 1024) == ("r3c3", ["r3c3"])

    transform = from_origin(500000.0, 3000000.0, 6.0, 6.0)
    bounds, footprint = compute_geo_bounds_and_footprint(transform, 0, 0, 256, 256)
    assert bounds == (500000.0, 2998464.0, 501536.0, 3000000.0)
    assert footprint["type"] == "Polygon"
    assert len(footprint["coordinates"][0]) == 5


def test_valid_and_cloud_fraction_calculation() -> None:
    tile = np.full((4, 64, 64), 1000, dtype=np.uint16)
    tile[:, :32, :32] = 8500  # 25% cloud
    valid_f, cloud_f = compute_valid_and_cloud_fractions(tile)
    assert valid_f == 1.0
    assert cloud_f == pytest.approx(0.25, abs=1e-4)


def test_embedder_tiers_and_refusal_to_mix_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    emb_c = select_embedder(empty_models)
    assert emb_c.tier_id == TIER_C
    assert emb_c.info()["fallback_active"] is True

    # Mock open_clip + torch to verify Tier A / Tier B weight priority without downloads
    fake_torch = ModuleType("torch")
    fake_torch.no_grad = MagicMock(
        return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)
    )
    fake_torch.zeros = lambda *a, **kw: MagicMock()

    fake_model = MagicMock()
    encoded = MagicMock()
    encoded.norm.return_value = 1.0
    encoded.__truediv__ = lambda self, other: self
    encoded.__getitem__ = lambda self, idx: MagicMock(
        cpu=lambda: MagicMock(numpy=lambda: np.ones(16, dtype=np.float32))
    )
    encoded.shape = (1, 16)
    fake_model.encode_image.return_value = encoded
    fake_model.encode_text.return_value = encoded

    fake_open_clip = ModuleType("open_clip")
    fake_open_clip.create_model_and_transforms = lambda arch, pretrained=None: (
        fake_model,
        None,
        lambda img: MagicMock(unsqueeze=lambda n: MagicMock()),
    )
    fake_open_clip.get_tokenizer = lambda arch: (lambda texts: texts)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)

    tier_b_dir = tmp_path / "models_b"
    tier_b_dir.mkdir()
    (tier_b_dir / "openclip_vit_b_32.pt").write_bytes(b"weights")
    emb_b = select_embedder(tier_b_dir)
    assert emb_b.tier_id == TIER_B

    tier_a_dir = tmp_path / "models_a"
    tier_a_dir.mkdir()
    (tier_a_dir / "openclip_vit_b_32.pt").write_bytes(b"weights")
    (tier_a_dir / "RemoteCLIP-ViT-B-32.pt").write_bytes(b"weights")
    emb_a = select_embedder(tier_a_dir)
    assert emb_a.tier_id == TIER_A

    # Refusal to mix embedder tiers in one VectorIndex
    idx_dir = tmp_path / "idx"
    vi = VectorIndex(
        index_dir=idx_dir,
        embedder_tier=TIER_C,
        embedder_model="handcrafted-spectral-texture-v1",
        dim=64,
    )
    v = np.random.default_rng(1).random((2, 64), dtype=np.float32)
    vi.add([1, 2], v, embedder_tier=TIER_C, embedder_model="handcrafted-spectral-texture-v1")
    vi.save()

    with pytest.raises(TierMismatchError, match="Refusing to mix embedder tiers"):
        VectorIndex.load(idx_dir, expected_tier=TIER_A, expected_dim=16)

    with pytest.raises(TierMismatchError, match="Refusing to mix embedder tiers"):
        vi.add([3], np.ones((1, 16), dtype=np.float32), embedder_tier=TIER_A)

    # Verify numpy_cosine fallback works identically
    np_idx = VectorIndex(
        index_dir=tmp_path / "np_idx",
        embedder_tier=TIER_C,
        embedder_model="handcrafted-spectral-texture-v1",
        dim=64,
        backend="numpy_cosine",
    )
    np_idx.add([10, 20], v, embedder_tier=TIER_C, embedder_model="handcrafted-spectral-texture-v1")
    np_idx.save()
    loaded_np = VectorIndex.load(tmp_path / "np_idx", expected_tier=TIER_C, expected_dim=64)
    hits = loaded_np.search(v[0], k=1)
    assert hits[0][0] == 10
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_ingest_full_and_incremental_no_rebuild(tmp_path: Path) -> None:
    scenes_dir = tmp_path / "scenes"
    db_path = tmp_path / "terralens.db"
    thumbs_dir = tmp_path / "thumbnails"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    models_dir.mkdir()

    _write_test_scene(
        scenes_dir / "scene_001_SensorA_2023-01-15.tif",
        scene_id="scene_001",
        sensor="SensorA",
        dt="2023-01-15T05:30:00Z",
        kind="forest",
        size=512,
        with_cloud_quadrant=True,
    )
    _write_test_scene(
        scenes_dir / "scene_002_SensorB_2023-04-15.tif",
        scene_id="scene_002",
        sensor="SensorB",
        dt="2023-04-15T05:30:00Z",
        kind="buildings",
        size=512,
    )

    stats1 = run_ingestion(
        scenes_dir=scenes_dir,
        db_path=db_path,
        thumbnails_dir=thumbs_dir,
        index_dir=index_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        rebuild=True,
    )
    assert stats1["index_rebuilt"] is True
    assert stats1["scene_count"] == 2
    assert stats1["tile_count"] == 18  # 2 scenes x 3x3 (512px with 256px/32px overlap)
    assert stats1["embedder"]["tier"] == TIER_C
    assert stats1["index"]["backend"] == "faiss_hnsw"
    assert (reports_dir / "build_stats.json").is_file()

    # Verify SQLite metadata & PNG thumbnails
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM tiles ORDER BY faiss_id").fetchall()
        assert len(rows) == 18
        for row in rows:
            assert row["crs"] == "EPSG:32643"
            assert row["cell_id"].startswith("r")
            assert row["valid_pixel_fraction"] == pytest.approx(1.0)
            assert Path(row["thumbnail_path"]).is_file()
            with Image.open(row["thumbnail_path"]) as im:
                assert im.size == (256, 256)
            fp = json.loads(row["footprint_json"])
            assert fp["type"] == "Polygon"
        cloudy_tile = conn.execute(
            "SELECT cloud_fraction FROM tiles WHERE id = 'scene_001_r00c00'"
        ).fetchone()
        assert cloudy_tile["cloud_fraction"] > 0.9
    finally:
        conn.close()

    # Re-running incremental without new scenes skips all existing scenes by sha256
    stats_skip = run_ingestion(
        scenes_dir=scenes_dir,
        db_path=db_path,
        thumbnails_dir=thumbs_dir,
        index_dir=index_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        rebuild=False,
    )
    assert stats_skip["index_rebuilt"] is False
    assert stats_skip["added_scenes"] == 0
    assert stats_skip["skipped_scenes"] == 2
    assert stats_skip["tile_count"] == 18

    # Add ONE new distinctive water scene and ingest incrementally (no rebuild!)
    new_scene_path = scenes_dir / "scene_003_SensorA_2023-07-15.tif"
    _write_test_scene(
        new_scene_path,
        scene_id="scene_003",
        sensor="SensorA",
        dt="2023-07-15T05:30:00Z",
        kind="water",
        size=512,
    )
    stats_inc = run_ingestion(
        scenes_dir=scenes_dir,
        db_path=db_path,
        thumbnails_dir=thumbs_dir,
        index_dir=index_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        explicit_scene_paths=[new_scene_path],
        rebuild=False,
    )
    assert stats_inc["index_rebuilt"] is False
    assert stats_inc["added_scenes"] == 1
    assert stats_inc["added_tiles"] == 9
    assert stats_inc["tile_count"] == 27

    # Query the index for "water bodies" and verify a scene_003 tile ranks #1
    emb = HandcraftedEmbedder()
    vi = VectorIndex.load(index_dir, expected_tier=TIER_C, expected_dim=emb.dim)
    assert vi.ntotal == 27
    q_vec = emb.embed_text("water bodies")
    hits = vi.search(q_vec, k=3)
    top_fid = hits[0][0]

    conn = get_connection(db_path)
    try:
        top_row = conn.execute(
            "SELECT scene_id, id FROM tiles WHERE faiss_id = ?", (top_fid,)
        ).fetchone()
        assert top_row is not None
        assert top_row["scene_id"] == "scene_003"
    finally:
        conn.close()

    # Verify /system/info exposes tile_count and active_embedder_tier
    app = create_app(
        db_path=db_path,
        frontend_dist_dir=tmp_path / "no_dist",
        models_dir=models_dir,
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app) as client:
        info = client.get("/system/info").json()
        assert info["tile_count"] == 27
        assert info["scene_count"] == 3
        assert info["active_embedder_tier"] == TIER_C
