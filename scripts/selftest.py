"""End-to-end offline proof and capability self-test for TerraLens (Part 8).

Usage:
    .venv\\Scripts\\python.exe scripts/selftest.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from rasterio.crs import CRS
from rasterio.transform import from_origin

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import (
    CHANGE_MEDIA_DIR,
    CHANGE_THRESHOLD_PATH,
    EVAL_REPORT_PATH,
    FRONTEND_DIST_DIR,
    INDEX_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SCENES_DIR,
    THUMBNAILS_DIR,
    get_db_path,
)
from backend.ingest.pipeline import run_ingestion
from backend.main import create_app


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", ""}

# Known static error-doc, license, and attribution strings embedded inside
# third-party npm packages (never fetched or requested at runtime).
_VENDOR_STATIC_URL_PATTERNS = (
    "https://react.dev/errors/",
    "https://reactrouter.com/",
    "https://redux.js.org/Errors",
    "https://redux-toolkit.js.org/Errors",
    "https://tailwindcss.com",
    "https://leafletjs.com",
    "https://bit.ly/3cXEKWf",
)

_URL_RE = re.compile(r"https?://[^\s\"'`),<>\\]+", re.IGNORECASE)


def _is_loopback(address: Any) -> bool:
    if isinstance(address, tuple) and address:
        host = str(address[0]).strip().lower()
        return host in _LOOPBACK_HOSTS
    if isinstance(address, str):
        return address.strip().lower() in _LOOPBACK_HOSTS
    return False


class OutboundNetworkBlockedError(OSError):
    """Raised when any code attempts a non-loopback socket connection during offline selftest."""


def install_outbound_network_blocker() -> tuple[list[str], Any]:
    """Patch socket connection APIs so any non-loopback outbound attempt raises and is recorded."""
    attempts: list[str] = []
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection

    def _guarded_connect(self_sock: socket.socket, address: Any) -> Any:
        if not _is_loopback(address):
            attempts.append(f"socket.connect({address!r})")
            raise OutboundNetworkBlockedError(f"Outbound connection blocked: {address!r}")
        return orig_connect(self_sock, address)

    def _guarded_connect_ex(self_sock: socket.socket, address: Any) -> int:
        if not _is_loopback(address):
            attempts.append(f"socket.connect_ex({address!r})")
            raise OutboundNetworkBlockedError(f"Outbound connection blocked: {address!r}")
        return orig_connect_ex(self_sock, address)

    def _guarded_create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
        if not _is_loopback(address):
            attempts.append(f"socket.create_connection({address!r})")
            raise OutboundNetworkBlockedError(f"Outbound connection blocked: {address!r}")
        return orig_create_connection(address, *args, **kwargs)

    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    socket.create_connection = _guarded_create_connection

    def restore() -> None:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection

    return attempts, restore


def scan_frontend_dist_for_external_urls(dist_dir: Path) -> dict[str, Any]:
    """Scan built frontend/dist for external http(s):// URLs, ignoring localhost & XML namespaces."""
    if not dist_dir.is_dir():
        return {
            "passed": False,
            "reason": f"Missing built frontend at {dist_dir}",
            "unexpected_urls": [],
            "vendor_static_urls": [],
        }

    unexpected: list[str] = []
    vendor_static: list[str] = []
    files = list(dist_dir.rglob("*.html")) + list(dist_dir.rglob("*.css")) + list(dist_dir.rglob("*.js"))

    for fpath in files:
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        rel = fpath.relative_to(dist_dir).as_posix()
        for match in _URL_RE.finditer(text):
            url = match.group(0)
            lower = url.lower()
            if (
                lower.startswith("http://localhost")
                or lower.startswith("https://localhost")
                or lower.startswith("http://127.0.0.1")
                or lower.startswith("https://127.0.0.1")
                or lower.startswith("http://[::1]")
                or lower.startswith("http://www.w3.org/")
                or lower.startswith("https://www.w3.org/")
            ):
                continue

            is_vendor_static_doc = fpath.suffix in {".js", ".css"} and any(
                url.startswith(pat) for pat in _VENDOR_STATIC_URL_PATTERNS
            )
            if is_vendor_static_doc:
                vendor_static.append(f"{rel}: {url}")
            else:
                unexpected.append(f"{rel}: {url}")

    return {
        "passed": len(unexpected) == 0,
        "unexpected_urls": sorted(set(unexpected)),
        "vendor_static_urls": sorted(set(vendor_static)),
    }


def _copy_workspace_artifacts(tmp_dir: Path) -> dict[str, Path]:
    db_copy = tmp_dir / "terralens.db"
    shutil.copy2(get_db_path(), db_copy)

    index_copy = tmp_dir / "index"
    if INDEX_DIR.is_dir():
        shutil.copytree(INDEX_DIR, index_copy)
    else:
        index_copy.mkdir(parents=True, exist_ok=True)

    thumbs_copy = tmp_dir / "thumbnails"
    if THUMBNAILS_DIR.is_dir():
        shutil.copytree(THUMBNAILS_DIR, thumbs_copy)
    else:
        thumbs_copy.mkdir(parents=True, exist_ok=True)

    media_copy = tmp_dir / "change_media"
    if CHANGE_MEDIA_DIR.is_dir():
        shutil.copytree(CHANGE_MEDIA_DIR, media_copy)
    else:
        media_copy.mkdir(parents=True, exist_ok=True)

    reports_copy = tmp_dir / "reports"
    reports_copy.mkdir(parents=True, exist_ok=True)

    scenes_copy = tmp_dir / "scenes"
    shutil.copytree(SCENES_DIR, scenes_copy)

    return {
        "db_path": db_copy,
        "index_dir": index_copy,
        "thumbs_dir": thumbs_copy,
        "media_dir": media_copy,
        "reports_dir": reports_copy,
        "scenes_dir": scenes_copy,
    }


def _write_extra_scene(path: Path) -> None:
    arr = np.full((4, 1024, 1024), 2200, dtype=np.uint16)
    arr[3] = 3900  # High NIR vegetation signature
    profile = {
        "driver": "GTiff",
        "height": 1024,
        "width": 1024,
        "count": 4,
        "dtype": rasterio.uint16,
        "crs": CRS.from_epsg(32643),
        "transform": from_origin(500000.0, 3000000.0, 6.0, 6.0),
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        dst.update_tags(
            ACQUISITION_DATETIME="2025-01-15T05:30:00Z",
            SENSOR="SensorA",
            SCENE_ID="scene_009_selftest",
            DATASET="Synthetic demo archive",
        )


def run_selftest() -> tuple[bool, list[dict[str, str]]]:
    outbound_attempts, restore_socket = install_outbound_network_blocker()
    results: list[dict[str, str]] = []

    try:
        with tempfile.TemporaryDirectory() as td:
            paths = _copy_workspace_artifacts(Path(td))
            app = create_app(
                db_path=paths["db_path"],
                frontend_dist_dir=FRONTEND_DIST_DIR,
                models_dir=MODELS_DIR,
                index_dir=paths["index_dir"],
                thumbnails_dir=paths["thumbs_dir"],
                change_media_dir=paths["media_dir"],
                change_threshold_path=CHANGE_THRESHOLD_PATH,
                eval_report_path=EVAL_REPORT_PATH,
                network_checker=lambda: {
                    "status": "OFFLINE",
                    "detail": "Selftest outbound network guard active",
                },
            )

            with TestClient(app) as client:
                # 2.2.1 Free-text and image search with filters
                try:
                    t1 = client.post(
                        "/search/text",
                        json={
                            "query": "newly built structures near a river",
                            "top_k": 5,
                            "filters": {"sensor": "SensorA", "max_cloud_fraction": 0.5},
                        },
                    )
                    assert t1.status_code == 200 and len(t1.json()["results"]) > 0
                    first_tid = t1.json()["results"][0]["tile_id"]
                    t2 = client.post(
                        "/search/image",
                        json={"tile_id": first_tid, "top_k": 5},
                    )
                    assert t2.status_code == 200 and len(t2.json()["results"]) > 0
                    results.append(
                        {
                            "id": "2.2.1",
                            "capability": "Free-text and image search with filters",
                            "status": "PASS",
                            "detail": f"Text top hit {first_tid}; image search returned {len(t2.json()['results'])} matches",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "id": "2.2.1",
                            "capability": "Free-text and image search with filters",
                            "status": "FAIL",
                            "detail": str(exc),
                        }
                    )

                # 2.2.2 Multi-temporal change analysis with earliest observation
                analyze_cands: list[dict[str, Any]] = []
                try:
                    ar = client.post("/change/analyze")
                    assert ar.status_code == 200
                    analyze_cands = ar.json()["candidates"]
                    reported = [c for c in analyze_cands if c["status"] != "suppressed"]
                    r2c1 = next((c for c in reported if c["cell_id"] == "r2c1"), None)
                    assert r2c1 is not None
                    assert r2c1["after_date"] == "2023-10-15T05:30:00Z"
                    assert r2c1["before_date"] == "2023-04-15T05:30:00Z"
                    results.append(
                        {
                            "id": "2.2.2",
                            "capability": "Multi-temporal change analysis with earliest observation",
                            "status": "PASS",
                            "detail": f"{len(reported)} reported changes; cloud-delayed r2c1 bracket 2023-04-15 -> 2023-10-15",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "id": "2.2.2",
                            "capability": "Multi-temporal change analysis with earliest observation",
                            "status": "FAIL",
                            "detail": str(exc),
                        }
                    )

                # 2.2.3 False-alarm suppression
                try:
                    suppressed = [c for c in analyze_cands if c["status"] == "suppressed"]
                    r3c3 = next((c for c in suppressed if c["cell_id"] == "r3c3"), None)
                    r2c2 = next((c for c in suppressed if c["cell_id"] == "r2c2"), None)
                    assert r3c3 is not None and r3c3["suppression_reason"] == "insufficient_persistence"
                    assert r2c2 is not None and r2c2["suppression_reason"] == "cloud/shadow"
                    results.append(
                        {
                            "id": "2.2.3",
                            "capability": "False-alarm suppression",
                            "status": "PASS",
                            "detail": f"{len(suppressed)} suppressed (r3c3 insufficient_persistence, r2c2 cloud/shadow)",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "id": "2.2.3",
                            "capability": "False-alarm suppression",
                            "status": "FAIL",
                            "detail": str(exc),
                        }
                    )

                # 2.2.4 Clustering and find-similar
                try:
                    cl_res = client.get("/discovery/clusters")
                    assert cl_res.status_code == 200
                    cdata = cl_res.json()
                    assert cdata["count"] >= 200 and len(cdata["clusters"]) >= 2
                    sample_tid = cdata["points"][0]["tile_id"]
                    sim_res = client.get(f"/discovery/similar?tile_id={sample_tid}&top_k=5")
                    assert sim_res.status_code == 200 and len(sim_res.json()["results"]) == 5
                    results.append(
                        {
                            "id": "2.2.4",
                            "capability": "Clustering and find-similar",
                            "status": "PASS",
                            "detail": f"{cdata['clustering_method']} + {cdata['projection_method']} on {cdata['count']} tiles; 5 similar returned",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "id": "2.2.4",
                            "capability": "Clustering and find-similar",
                            "status": "FAIL",
                            "detail": str(exc),
                        }
                    )

                # 2.2.5 Review queue, audit trail, feedback re-ranking, exports (zero audit deletions)
                try:
                    q0 = client.get("/review/queue").json()
                    before_top = q0["items"][0]["id"]
                    # Confirm bottom construction or reject top clearance to shift Rocchio order
                    confirm_id = next(
                        (i["id"] for i in q0["items"] if i["cell_id"] == "r2c1"),
                        q0["items"][-1]["id"],
                    )
                    reject_id = next(
                        (i["id"] for i in q0["items"] if i["cell_id"] == "r0c3"),
                        q0["items"][0]["id"],
                    )
                    c_resp = client.post(
                        f"/review/{confirm_id}",
                        json={"decision": "confirm", "note": "Selftest confirm"},
                    )
                    r_resp = client.post(
                        f"/review/{reject_id}",
                        json={"decision": "reject", "note": "Selftest reject"},
                    )
                    assert c_resp.status_code == 200 and r_resp.status_code == 200

                    q1 = client.get("/review/queue").json()
                    assert q1["feedback_active"] is True
                    assert any(it["rank"] != it["base_rank"] for it in q1["items"])

                    # Undo one decision via append-only audit row (never deleting audit rows)
                    logs_pre = client.get("/audit/logs?limit=200").json()["count"]
                    u_resp = client.post(
                        f"/review/{confirm_id}",
                        json={"decision": "undo", "note": "Selftest undo"},
                    )
                    assert u_resp.status_code == 200
                    logs_post = client.get("/audit/logs?limit=200").json()["count"]
                    assert logs_post == logs_pre + 1

                    # GeoJSON + CSV exports parse cleanly
                    geo_resp = client.get("/export?format=geojson")
                    csv_resp = client.get("/export?format=csv")
                    assert geo_resp.status_code == 200 and csv_resp.status_code == 200
                    geo = json.loads(geo_resp.text)
                    assert geo["type"] == "FeatureCollection" and geo["dataset_label"] == "Synthetic demo archive"
                    csv_rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
                    assert len(csv_rows) == len([c for c in analyze_cands if c["status"] != "suppressed"])

                    results.append(
                        {
                            "id": "2.2.5",
                            "capability": "Review queue, audit trail, feedback re-ranking, exports",
                            "status": "PASS",
                            "detail": f"Queue top moved from {before_top}; undo added row ({logs_pre}->{logs_post}); GeoJSON & CSV valid",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "id": "2.2.5",
                            "capability": "Review queue, audit trail, feedback re-ranking, exports",
                            "status": "FAIL",
                            "detail": str(exc),
                        }
                    )

            # 2.2.6 Incremental ingestion without rebuild + zero outbound network + clean dist
            try:
                existing_tifs = sorted(paths["scenes_dir"].glob("*.tif"))
                assert existing_tifs, "No existing GeoTIFF scenes copied for incremental test"
                new_tif = paths["scenes_dir"] / "scene_009_SensorA_2025-01-15.tif"
                _write_extra_scene(new_tif)
                inc_stats = run_ingestion(
                    scenes_dir=paths["scenes_dir"],
                    db_path=paths["db_path"],
                    thumbnails_dir=paths["thumbs_dir"],
                    index_dir=paths["index_dir"],
                    models_dir=MODELS_DIR,
                    reports_dir=paths["reports_dir"],
                    explicit_scene_paths=[existing_tifs[0], new_tif],
                    rebuild=False,
                )
                assert inc_stats["index_rebuilt"] is False, f"Expected rebuild=False, got {inc_stats}"
                assert inc_stats["added_scenes"] == 1, f"Expected added_scenes=1, got {inc_stats}"
                assert inc_stats["skipped_scenes"] == 1, f"Expected skipped_scenes=1, got {inc_stats}"
                assert inc_stats["tile_count"] == 225, f"Expected tile_count=225, got {inc_stats}"

                dist_scan = scan_frontend_dist_for_external_urls(FRONTEND_DIST_DIR)
                assert dist_scan["passed"], f"External URLs found in dist: {dist_scan['unexpected_urls']}"
                assert len(outbound_attempts) == 0, f"Outbound socket attempts: {outbound_attempts}"

                vendor_count = len(dist_scan["vendor_static_urls"])
                results.append(
                    {
                        "id": "2.2.6",
                        "capability": "Incremental ingestion without rebuild & offline operation",
                        "status": "PASS",
                        "detail": (
                            f"Added 1 scene (200->225 tiles, rebuild=False); 0 outbound socket calls; "
                            f"0 external asset/runtime URLs ({vendor_count} vendor static doc/license strings)"
                        ),
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "id": "2.2.6",
                        "capability": "Incremental ingestion without rebuild & offline operation",
                        "status": "FAIL",
                        "detail": str(exc),
                    }
                )
    finally:
        restore_socket()

    all_passed = all(r["status"] == "PASS" for r in results) and len(outbound_attempts) == 0
    return all_passed, results


def main() -> int:
    ok, rows = run_selftest()
    print("=== TerraLens Offline Self-Test ===")
    for row in rows:
        print(f"[{row['status']}] {row['id']} {row['capability']} — {row['detail']}")
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
