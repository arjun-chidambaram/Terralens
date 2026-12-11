"""Tests for the TerraLens Synthetic demo archive generator (scripts/make_demo_data.py)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio

from scripts import make_demo_data


@pytest.fixture(scope="module")
def generated_archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("demo_archive")
    summary = make_demo_data.generate_archive(out_dir, seed=42, force=False)
    assert summary["scenes"] == 8
    return out_dir


def test_archive_files_geotiff_metadata_and_sha256(generated_archive: Path) -> None:
    manifest_path = generated_archive / "scenes" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "Synthetic demo archive"
    assert len(manifest["scenes"]) == 8

    previews = sorted((generated_archive / "previews").glob("*.png"))
    assert len(previews) == 9
    assert (generated_archive / "previews" / "timeline_overview.png").is_file()
    assert (generated_archive / "README.md").is_file()

    for entry in manifest["scenes"]:
        tif_path = generated_archive / entry["path"]
        assert tif_path.is_file()
        actual_sha = hashlib.sha256(tif_path.read_bytes()).hexdigest()
        assert actual_sha == entry["sha256"]

        with rasterio.open(tif_path) as src:
            assert src.count == 4
            assert src.dtypes == ("uint16", "uint16", "uint16", "uint16")
            assert src.width == 1024
            assert src.height == 1024
            assert src.crs.to_epsg() == 32643
            assert src.res == (6.0, 6.0)
            assert (src.transform.c, src.transform.f) == (500000.0, 3000000.0)
            assert src.block_shapes == [(256, 256)] * 4
            assert src.compression.name.lower() == "deflate"
            assert src.descriptions == ("Red", "Green", "Blue", "NIR")

            tags = src.tags()
            assert tags["DATASET"] == "Synthetic demo archive"
            assert tags["SCENE_ID"] == entry["id"]
            assert tags["SENSOR"] == entry["sensor"]
            assert tags["GENERATOR_SEED"] == "42"
            parsed_dt = datetime.fromisoformat(tags["ACQUISITION_DATETIME"].replace("Z", "+00:00"))
            assert parsed_dt.year in (2023, 2024)


def test_determinism_and_no_overwrite_without_force(
    generated_archive: Path, tmp_path: Path
) -> None:
    with pytest.raises(FileExistsError):
        make_demo_data.generate_archive(generated_archive, seed=42, force=False)

    second_dir = tmp_path / "seed42_copy"
    make_demo_data.generate_archive(second_dir, seed=42, force=False)

    m1 = json.loads((generated_archive / "scenes" / "manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((second_dir / "scenes" / "manifest.json").read_text(encoding="utf-8"))
    for s1, s2 in zip(m1["scenes"], m2["scenes"], strict=True):
        with rasterio.open(generated_archive / s1["path"]) as src1, rasterio.open(
            second_dir / s2["path"]
        ) as src2:
            assert np.array_equal(src1.read(), src2.read())


def test_ground_truth_schemas_bounds_persistence_and_splits(
    generated_archive: Path,
) -> None:
    gt_dir = generated_archive / "ground_truth"
    changes_doc = json.loads((gt_dir / "changes.json").read_text(encoding="utf-8"))
    no_change_doc = json.loads((gt_dir / "no_change_cases.json").read_text(encoding="utf-8"))
    rel_doc = json.loads((gt_dir / "retrieval_relevance.json").read_text(encoding="utf-8"))
    splits_doc = json.loads((gt_dir / "splits.json").read_text(encoding="utf-8"))

    for doc in (changes_doc, no_change_doc, rel_doc, splits_doc):
        assert "schema_version" in doc
        assert doc["dataset"] == "Synthetic demo archive"

    valid_cells = {f"r{r}c{c}" for r in range(4) for c in range(4)}
    min_x, min_y = 500000.0, 3000000.0 - 1024 * 6.0
    max_x, max_y = 500000.0 + 1024 * 6.0, 3000000.0

    # Check changes
    late_count = 0
    cloud_delayed_count = 0
    for chg in changes_doc["cases"]:
        x0, y0, x1, y1 = chg["pixel_bbox"]
        assert 0 <= x0 < x1 <= 1024
        assert 0 <= y0 < y1 <= 1024
        gx0, gy0, gx1, gy1 = chg["geo_bbox"]
        assert min_x <= gx0 < gx1 <= max_x
        assert min_y <= gy0 < gy1 <= max_y
        assert set(chg["cells"]).issubset(valid_cells)
        assert chg["first_visible_acquisition"] >= chg["onset_acquisition"]
        if chg["first_visible_acquisition"] > chg["onset_acquisition"]:
            cloud_delayed_count += 1
        if chg["expected_report"] is False:
            assert chg["reason"] == "insufficient_persistence"
            assert chg["onset_acquisition"] == 7
            late_count += 1
        else:
            assert (7 - chg["onset_acquisition"]) >= 2

    assert late_count == 1
    assert cloud_delayed_count >= 1
    assert len(changes_doc["cases"]) >= 8

    # Check no-change bounds
    for nc in no_change_doc["cases"]:
        x0, y0, x1, y1 = nc["pixel_bbox"]
        assert 0 <= x0 < x1 <= 1024
        assert 0 <= y0 < y1 <= 1024
        assert nc["expected_report"] is False
        assert set(nc["cells"]).issubset(valid_cells)

    # Check splits coverage and non-overlap
    all_case_ids = {c["id"] for c in changes_doc["cases"]} | {
        n["id"] for n in no_change_doc["cases"]
    }
    seen: set[str] = set()
    for split_name in ("train", "val", "test"):
        bucket = splits_doc["splits"][split_name]
        assert len(bucket["changes"]) >= 2
        assert len(bucket["no_change_cases"]) >= 2
        combined = set(bucket["changes"]) | set(bucket["no_change_cases"])
        assert seen.isdisjoint(combined)
        seen |= combined
    assert seen == all_case_ids

    # Check retrieval relevance
    expected_queries = {
        "newly built structures near a river",
        "large vehicle concentrations on open ground",
        "water bodies",
        "dense forest",
        "road network",
        "farmland",
    }
    found_queries = {q["query"] for q in rel_doc["queries"]}
    assert found_queries == expected_queries
    for q in rel_doc["queries"]:
        assert len(q["relevant_cells"]) >= 1
        for cell_entry in q["relevant_cells"]:
            assert cell_entry["cell_id"] in valid_cells
            assert cell_entry["relevance"] in (1, 2)


def test_ndvi_and_change_signal_sanity(generated_archive: Path) -> None:
    manifest = json.loads(
        (generated_archive / "scenes" / "manifest.json").read_text(encoding="utf-8")
    )
    scene_paths = [generated_archive / s["path"] for s in manifest["scenes"]]

    with rasterio.open(scene_paths[0]) as s0, rasterio.open(scene_paths[4]) as s4:
        arr0 = s0.read().astype(np.float32)  # (4, 1024, 1024)
        arr4 = s4.read().astype(np.float32)

    def mean_ndvi(arr: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
        red = arr[0, y0:y1, x0:x1]
        nir = arr[3, y0:y1, x0:x1]
        ndvi = (nir - red) / (nir + red + 1e-6)
        return float(np.mean(ndvi))

    # Forest cell r0c3 (x: 768..1024, y: 0..256) vs Lake center in r1c2 (x: 585..690, y: 335..420)
    # and Building cluster in r1c0 (x: 45..195, y: 295..460)
    forest_ndvi = mean_ndvi(arr0, 10, 240, 780, 1010)
    water_ndvi = mean_ndvi(arr0, 340, 415, 590, 685)
    building_ndvi = mean_ndvi(arr0, 295, 450, 45, 195)

    assert forest_ndvi > 0.50
    assert forest_ndvi > water_ndvi + 0.50
    assert forest_ndvi > building_ndvi + 0.35

    # Compare before/after absolute reflectance delta (after cloud masking) in:
    # - True change box chg_003 (r0c2 forest clearance: x 556..704, y 44..172)
    # - No-change cell r1c0 (x 0..256, y 256..512)
    def masked_mean_delta(
        a: np.ndarray, b: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> float:
        sa = a[:, y0:y1, x0:x1]
        sb = b[:, y0:y1, x0:x1]
        cloud_a = (sa[0] > 6000) & (sa[1] > 6000) & (sa[2] > 6000)
        cloud_b = (sb[0] > 6000) & (sb[1] > 6000) & (sb[2] > 6000)
        valid = ~(cloud_a | cloud_b)
        diff = np.abs(sb - sa).mean(axis=0)
        return float(np.mean(diff[valid]))

    chg_delta = masked_mean_delta(arr0, arr4, 556, 44, 704, 172)
    no_chg_delta = masked_mean_delta(arr0, arr4, 0, 256, 256, 512)
    assert chg_delta > no_chg_delta * 3.0
