"""Tests for TerraLens Part 3 retrieval API (/search/text, /search/image, filters, thumbnails)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from backend.config import INDEX_DIR, MODELS_DIR, THUMBNAILS_DIR, get_db_path
from backend.ingest import run_ingestion
from backend.main import create_app


def _write_scene(
    path: Path,
    *,
    scene_id: str,
    sensor: str,
    dt: str,
    origin_x: float,
    origin_y: float,
    kind: str,
    cloudy: bool = False,
) -> None:
    size = 256
    arr = np.zeros((4, size, size), dtype=np.uint16)
    if kind == "forest":
        arr[0], arr[1], arr[2], arr[3] = 540, 1260, 510, 4850
    elif kind == "water":
        arr[0], arr[1], arr[2], arr[3] = 390, 670, 860, 210
    elif kind == "buildings":
        arr[0], arr[1], arr[2], arr[3] = 3400, 3250, 3100, 2100
    if cloudy:
        arr[:, :128, :128] = 8800

    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 4,
        "dtype": rasterio.uint16,
        "crs": CRS.from_epsg(32643),
        "transform": from_origin(origin_x, origin_y, 6.0, 6.0),
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        for i, d in enumerate(["Red", "Green", "Blue", "NIR"], start=1):
            dst.set_band_description(i, d)
        dst.update_tags(
            ACQUISITION_DATETIME=dt,
            SENSOR=sensor,
            SCENE_ID=scene_id,
            DATASET="Synthetic demo archive",
        )


@pytest.fixture()
def retrieval_client(tmp_path: Path):
    scenes_dir = tmp_path / "scenes"
    db_path = tmp_path / "terralens.db"
    thumbs_dir = tmp_path / "thumbnails"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    models_dir.mkdir()

    _write_scene(
        scenes_dir / "s1.tif",
        scene_id="s1_forest",
        sensor="SensorA",
        dt="2023-01-15T05:30:00Z",
        origin_x=500000.0,
        origin_y=3000000.0,
        kind="forest",
        cloudy=False,
    )
    _write_scene(
        scenes_dir / "s2.tif",
        scene_id="s2_water",
        sensor="SensorB",
        dt="2023-07-15T05:30:00Z",
        origin_x=502000.0,
        origin_y=3000000.0,
        kind="water",
        cloudy=True,
    )
    _write_scene(
        scenes_dir / "s3.tif",
        scene_id="s3_bldg",
        sensor="SensorA",
        dt="2024-01-15T05:30:00Z",
        origin_x=504000.0,
        origin_y=3000000.0,
        kind="buildings",
        cloudy=False,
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
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app) as client:
        yield client


def test_text_search_filters_and_thumbnail_route(retrieval_client: TestClient) -> None:
    # Unfiltered text search
    resp = retrieval_client.post("/search/text", json={"query": "dense forest", "top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["latency_ms"] >= 0.0
    assert len(data["results"]) == 3
    top = data["results"][0]
    assert top["scene_id"] == "s1_forest"
    assert top["dataset"] == "Synthetic demo archive"
    assert top["thumbnail_url"].startswith("/thumbnails/")

    # Serve thumbnail via local static route
    thumb_resp = retrieval_client.get(top["thumbnail_url"])
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/png"

    # Sensor filter
    r_sensor = retrieval_client.post(
        "/search/text",
        json={"query": "water bodies", "filters": {"sensor": "SensorB"}},
    )
    assert r_sensor.status_code == 200
    assert [r["scene_id"] for r in r_sensor.json()["results"]] == ["s2_water"]

    # Max cloud fraction filter excludes s2_water (which is 25% cloud)
    r_cloud = retrieval_client.post(
        "/search/text",
        json={"query": "water bodies", "filters": {"max_cloud_fraction": 0.1}},
    )
    assert r_cloud.status_code == 200
    assert all(r["scene_id"] != "s2_water" for r in r_cloud.json()["results"])

    # Date range filter
    r_date = retrieval_client.post(
        "/search/text",
        json={
            "query": "buildings",
            "filters": {"date_from": "2024-01-01", "date_to": "2024-12-31"},
        },
    )
    assert r_date.status_code == 200
    assert [r["scene_id"] for r in r_date.json()["results"]] == ["s3_bldg"]

    # Bbox filter
    r_bbox = retrieval_client.post(
        "/search/text",
        json={
            "query": "forest",
            "filters": {"bbox": [501900.0, 2998000.0, 503600.0, 3000000.0]},
        },
    )
    assert r_bbox.status_code == 200
    assert [r["scene_id"] for r in r_bbox.json()["results"]] == ["s2_water"]

    # Empty result when filters exclude everything
    r_empty = retrieval_client.post(
        "/search/text",
        json={"query": "forest", "filters": {"sensor": "NonExistentSensor"}},
    )
    assert r_empty.status_code == 200
    assert r_empty.json()["results"] == []


def test_image_search_by_tile_id_and_file_upload(retrieval_client: TestClient) -> None:
    # Tile ID ("More like this")
    resp = retrieval_client.post(
        "/search/image",
        json={"tile_id": "s1_forest_r00c00", "top_k": 5, "exclude_self": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "image"
    assert all(r["tile_id"] != "s1_forest_r00c00" for r in data["results"])
    assert len(data["results"]) == 2

    # Uploaded PNG image (dark-blue water-like RGB patch)
    buf = io.BytesIO()
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = 10
    arr[:, :, 1] = 18
    arr[:, :, 2] = 24
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    buf.seek(0)

    up_resp = retrieval_client.post(
        "/search/image",
        files={"file": ("water_chip.png", buf.read(), "image/png")},
        data={"top_k": "3"},
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()
    assert up_data["mode"] == "image"
    assert len(up_data["results"]) == 3


def test_error_handling_bad_filters_corrupt_upload_and_missing_index(tmp_path: Path) -> None:
    empty_app = create_app(
        db_path=tmp_path / "missing.db",
        frontend_dist_dir=tmp_path / "no_dist",
        models_dir=tmp_path / "no_models",
        index_dir=tmp_path / "no_index",
        thumbnails_dir=tmp_path / "no_thumbs",
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(empty_app) as client:
        # Missing index -> clean 503
        missing_resp = client.post("/search/text", json={"query": "water bodies"})
        assert missing_resp.status_code == 503

        # Bad bbox (west >= east) -> 422 validation error
        bad_bbox = client.post(
            "/search/text",
            json={"query": "water", "filters": {"bbox": [505000, 3000000, 500000, 3001000]}},
        )
        assert bad_bbox.status_code == 422

        # Bad date range (date_from > date_to) -> 400
        bad_date = client.post(
            "/search/text",
            json={
                "query": "water",
                "filters": {"date_from": "2024-10-01", "date_to": "2023-01-01"},
            },
        )
        assert bad_date.status_code == 400

        # Corrupt image upload -> 400
        bad_img = client.post(
            "/search/image",
            files={"file": ("broken.png", b"not-an-image", "image/png")},
        )
        assert bad_img.status_code == 400


def test_real_archive_example_queries() -> None:
    """Verify the two Part 3 example queries on the real 200-tile Tier C archive."""
    if not (INDEX_DIR / "index_meta.json").is_file() or not get_db_path().is_file():
        pytest.skip("Real archive index not built in workspace")

    app = create_app(network_checker=lambda: {"status": "OFFLINE"})
    with TestClient(app) as client:
        r1 = client.post(
            "/search/text",
            json={"query": "newly built structures near a river", "top_k": 5},
        )
        assert r1.status_code == 200
        res1 = r1.json()["results"]
        assert len(res1) == 5
        assert any(r["cell_id"] in {"r1c1", "r2c1"} for r in res1)

        r2 = client.post(
            "/search/text",
            json={"query": "large vehicle concentrations on open ground", "top_k": 5},
        )
        assert r2.status_code == 200
        res2 = r2.json()["results"]
        assert len(res2) == 5
        assert all(r["cell_id"] in {"r3c2", "r3c3", "r1c0", "r2c3"} for r in res2)
