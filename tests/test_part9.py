"""Tests for Part 9: static preview snapshot export, preview build safety, and Vercel config."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

from backend.config import BASE_DIR, EVAL_REPORT_PATH, FRONTEND_DIST_DIR
from scripts.export_preview import (
    DEFAULT_OUT_DIR,
    MAX_TOTAL_BYTES,
    PRECOMPUTED_QUERIES,
    SNAPSHOT_DESCRIPTION,
)
from scripts.selftest import scan_frontend_dist_for_external_urls
from scripts.tasks import parse_cli_args


FRONTEND_DIR = BASE_DIR / "frontend"
DIST_PREVIEW_DIR = FRONTEND_DIR / "dist-preview"
VERCEL_CONFIG_PATH = FRONTEND_DIR / "vercel.json"


def test_preview_snapshot_evaluation_matches_real_byte_for_byte() -> None:
    snap_eval = DEFAULT_OUT_DIR / "evaluation.json"
    assert EVAL_REPORT_PATH.is_file(), "Missing reports/evaluation.json"
    assert snap_eval.is_file(), "Missing frontend/public/preview-data/evaluation.json"
    assert snap_eval.read_bytes() == EVAL_REPORT_PATH.read_bytes()


def test_preview_snapshot_manifest_and_contents() -> None:
    manifest_path = DEFAULT_OUT_DIR / "manifest.json"
    assert manifest_path.is_file(), "Missing preview manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["description"] == SNAPSHOT_DESCRIPTION
    assert manifest["dataset_label"] == "Synthetic demo archive"
    assert manifest["exported_at"]
    assert manifest["git_commit"]
    assert manifest["total_bytes"] <= MAX_TOTAL_BYTES
    assert manifest["precomputed_queries"] == PRECOMPUTED_QUERIES

    queries = json.loads((DEFAULT_OUT_DIR / "search_queries.json").read_text(encoding="utf-8"))
    assert set(queries.keys()) == {q.lower() for q in PRECOMPUTED_QUERIES}
    for q_data in queries.values():
        assert len(q_data["results"]) <= 12
        assert len(q_data["results"]) > 0

    similar = json.loads((DEFAULT_OUT_DIR / "search_similar.json").read_text(encoding="utf-8"))
    for q_data in queries.values():
        for row in q_data["results"]:
            assert row["tile_id"] in similar

    # Verify downscaled candidate media dimensions <= 512 px and referenced files exist
    cands = json.loads((DEFAULT_OUT_DIR / "change_candidates.json").read_text(encoding="utf-8"))
    assert cands["reported_count"] > 0 and cands["suppressed_count"] > 0
    for cand in cands["candidates"]:
        for key in ("before_image_url", "after_image_url", "mask_overlay_url"):
            url = cand[key]
            assert url.startswith("/preview-data/media/")
            rel = url.removeprefix("/preview-data/")
            img_path = DEFAULT_OUT_DIR / rel
            assert img_path.is_file(), f"Missing preview media file {img_path}"
            with Image.open(img_path) as img:
                assert max(img.width, img.height) <= 512

    for req_file in (
        "system_info.json",
        "search_extent.json",
        "change_scenes.json",
        "discovery_clusters.json",
        "discovery_similar.json",
        "review_queue.json",
        "audit_logs.json",
        "audit_provenance.json",
    ):
        assert (DEFAULT_OUT_DIR / req_file).is_file(), f"Missing {req_file}"


def test_preview_build_contains_no_backend_write_calls() -> None:
    assert DIST_PREVIEW_DIR.is_dir(), "Missing frontend/dist-preview; run scripts/tasks.py build-preview"
    js_files = list((DIST_PREVIEW_DIR / "assets").glob("*.js"))
    assert js_files, "No compiled JS assets found in frontend/dist-preview/assets"

    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in js_files)

    # Preview mode banner and badge strings must be compiled in
    assert "Preview (static snapshot)" in combined
    assert "The real TerraLens runs fully offline on the analyst's own machine." in combined

    # Ensure write fetch calls / live mutating endpoints are stripped out by Vite preview build
    assert not re.search(r'method\s*:\s*["\']POST["\']', combined), "POST method found in dist-preview bundle"
    assert "/change/analyze" not in combined, "Live /change/analyze write path found in dist-preview"
    assert "/search/text" not in combined, "Live /search/text POST path found in dist-preview"
    assert "/search/image" not in combined, "Live /search/image POST path found in dist-preview"
    assert not re.search(r'fetch\([^)]*["\']/review/', combined), "Live /review/ fetch call found in dist-preview"


def test_normal_build_unchanged_and_vercel_config_valid() -> None:
    assert FRONTEND_DIST_DIR.is_dir(), "Missing frontend/dist; run scripts/tasks.py build-ui"
    js_files = list((FRONTEND_DIST_DIR / "assets").glob("*.js"))
    assert js_files
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in js_files)
    assert "Preview (static snapshot)" not in combined

    dist_scan = scan_frontend_dist_for_external_urls(FRONTEND_DIST_DIR)
    assert dist_scan["passed"] is True, f"External URLs in dist: {dist_scan['unexpected_urls']}"

    assert VERCEL_CONFIG_PATH.is_file()
    vcfg = json.loads(VERCEL_CONFIG_PATH.read_text(encoding="utf-8"))
    assert vcfg["framework"] == "vite"
    assert vcfg["outputDirectory"] == "dist-preview"
    assert vcfg["buildCommand"] == "npm run build:preview"
    assert any(
        r.get("source") == "/(.*)" and r.get("destination") == "/index.html"
        for r in vcfg.get("rewrites", [])
    )

    parsed = parse_cli_args(["build-preview"])
    assert parsed.command == "build-preview"
