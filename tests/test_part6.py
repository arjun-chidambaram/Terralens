"""Backend tests for TerraLens Part 6: discovery, review queue, Rocchio feedback, audit, export."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import CHANGE_THRESHOLD_PATH, DATA_DIR, get_db_path
from backend.db import get_connection, init_db
from backend.discovery.service import cluster_embeddings, project_embeddings_2d
from backend.ingest import run_ingestion
from backend.main import create_app
from tests.test_change import _make_scene_array, _write_mini_tif


def _seed_review_candidates(db_path: Path, media_dir: Path) -> list[dict[str, object]]:
    """Insert 4 realistic pending candidates backed by real scenes/tiles for fast deterministic Part 6 tests."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        scene_rows = conn.execute(
            "SELECT id, sensor, captured_at FROM scenes ORDER BY captured_at ASC"
        ).fetchall()
        s_before = str(scene_rows[0]["id"])
        s_after = str(scene_rows[-1]["id"])
        b_date = str(scene_rows[0]["captured_at"])
        a_date = str(scene_rows[-1]["captured_at"])

        tiles = conn.execute(
            "SELECT id, scene_id, cell_id, x_min, y_min, x_max, y_max FROM tiles"
        ).fetchall()
        tile_by_scene_cell = {
            (str(r["scene_id"]), str(r["cell_id"])): r for r in tiles
        }
        any_tile = tiles[0]

        specs = [
            (
                "cand_p1",
                "r0c1",
                "construction",
                0.82,
                0.78,
                ["ndvi_delta (-0.210)", "ndwi_delta (+0.180)", "brightness_delta (+0.095)", "built_up_delta (+0.310)", "embedding_dist (0.140)"],
            ),
            (
                "cand_p2",
                "r0c2",
                "road_development",
                0.76,
                0.75,
                ["ndvi_delta (-0.080)", "ndwi_delta (+0.030)", "brightness_delta (-0.075)", "built_up_delta (+0.090)", "embedding_dist (0.090)"],
            ),
            (
                "cand_p3",
                "r1c1",
                "construction",
                0.71,
                0.69,
                ["ndvi_delta (-0.220)", "ndwi_delta (+0.190)", "brightness_delta (+0.105)", "built_up_delta (+0.330)", "embedding_dist (0.160)"],
            ),
            (
                "cand_p4",
                "r1c2",
                "water_extent_variation",
                0.68,
                0.64,
                ["ndvi_delta (-0.310)", "ndwi_delta (+0.580)", "brightness_delta (-0.150)", "built_up_delta (+0.540)", "embedding_dist (0.210)"],
            ),
        ]
        inserted = []
        for cid, cell_id, ctype, score, conf, sigs in specs:
            bt = tile_by_scene_cell.get((s_before, cell_id), any_tile)
            at = tile_by_scene_cell.get((s_after, cell_id), any_tile)
            bbox = [float(at["x_min"]), float(at["y_min"]), float(at["x_max"]), float(at["y_max"])]
            geom = {
                "type": "Polygon",
                "coordinates": [[
                    [bbox[0], bbox[3]],
                    [bbox[2], bbox[3]],
                    [bbox[2], bbox[1]],
                    [bbox[0], bbox[1]],
                    [bbox[0], bbox[3]],
                ]],
            }
            cdir = media_dir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            png_bytes = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            (cdir / "before.png").write_bytes(png_bytes)
            (cdir / "after.png").write_bytes(png_bytes)
            (cdir / "mask_overlay.png").write_bytes(png_bytes)

            exp = {
                "signals_used": sigs,
                "confounders_suppressed": ["registration shift corrected", "sensor histogram matched"],
                "processing_steps": [
                    "co_registration_phase_correlation",
                    "radiometric_histogram_matching",
                    "quality_masks_cloud_shadow_haze_snow",
                    "fused_index_and_embedding_evidence",
                    "seasonal_cycle_suppression",
                    "temporal_persistence_min_2_obs",
                ],
                "blob_area_px": 4200,
                "supporting_later_observations": 2,
            }
            conn.execute(
                """
                INSERT INTO change_candidates (
                    id, before_tile_id, after_tile_id, scene_before_id, scene_after_id,
                    cell_id, change_score, confidence, change_type, status,
                    before_date, after_date, residual_shift_px, bbox_json, pixel_bbox_json,
                    geometry_json, before_image_path, after_image_path, mask_overlay_path,
                    explanation_json, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, 0.08, ?, '[0,0,256,256]', ?, ?, ?, ?, ?, '{}')
                """,
                (
                    cid,
                    str(bt["id"]),
                    str(at["id"]),
                    s_before,
                    s_after,
                    cell_id,
                    score,
                    conf,
                    ctype,
                    b_date,
                    a_date,
                    json.dumps(bbox),
                    json.dumps(geom),
                    (cdir / "before.png").as_posix(),
                    (cdir / "after.png").as_posix(),
                    (cdir / "mask_overlay.png").as_posix(),
                    json.dumps(exp),
                ),
            )
            inserted.append({"id": cid, "type": ctype, "confidence": conf})
        conn.commit()
        return inserted
    finally:
        conn.close()


def _build_fixture_env(tmp_path: Path) -> dict[str, Path]:
    scenes_dir = tmp_path / "scenes"
    db_path = tmp_path / "terralens.db"
    thumbs_dir = tmp_path / "thumbs"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    media_dir = tmp_path / "change_media"
    thr_path = models_dir / "change_threshold.json"
    models_dir.mkdir()
    thr_path.write_text(
        json.dumps(
            {
                "confidence_threshold": 0.42,
                "target_precision": 0.9,
                "split_used": "val_only",
            }
        ),
        encoding="utf-8",
    )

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
                seed=80 + i,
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
    _seed_review_candidates(db_path, media_dir)

    return {
        "db_path": db_path,
        "thumbs_dir": thumbs_dir,
        "index_dir": index_dir,
        "models_dir": models_dir,
        "media_dir": media_dir,
        "thr_path": thr_path,
        "no_dist": tmp_path / "no_dist",
    }


def _make_app(env: dict[str, Path]) -> TestClient:
    return TestClient(
        create_app(
            db_path=env["db_path"],
            frontend_dist_dir=env["no_dist"],
            models_dir=env["models_dir"],
            index_dir=env["index_dir"],
            thumbnails_dir=env["thumbs_dir"],
            change_media_dir=env["media_dir"],
            change_threshold_path=env["thr_path"],
            network_checker=lambda: {"status": "OFFLINE"},
        )
    )


def test_discovery_clustering_projection_and_similar(tmp_path: Path) -> None:
    # Unit checks on clustering fallback hierarchy + PCA 2D projection
    rng = np.random.default_rng(7)
    cluster_a = rng.normal(0.0, 0.05, size=(15, 16)) + np.array([1.0] + [0.0] * 15)
    cluster_b = rng.normal(0.0, 0.05, size=(15, 16)) + np.array([0.0, 1.0] + [0.0] * 14)
    vecs = np.vstack([cluster_a, cluster_b]).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    labels_hdb, method_hdb = cluster_embeddings(vecs)
    assert method_hdb == "HDBSCAN"
    assert len(set(labels_hdb.tolist()) - {-1}) >= 2

    labels_db, method_db = cluster_embeddings(vecs, force_method="DBSCAN")
    assert method_db == "DBSCAN"
    assert len(labels_db) == 30

    labels_km, method_km = cluster_embeddings(vecs, force_method="KMeans")
    assert method_km == "KMeans"
    assert len(set(labels_km.tolist())) >= 2

    coords, proj_method = project_embeddings_2d(vecs, force_method="PCA")
    assert proj_method == "PCA"
    assert coords.shape == (30, 2)

    # API checks on /discovery/clusters and /discovery/similar
    env = _build_fixture_env(tmp_path)
    with _make_app(env) as client:
        cres = client.get("/discovery/clusters")
        assert cres.status_code == 200
        cdata = cres.json()
        assert cdata["count"] >= 4
        assert cdata["clustering_method"] in ("HDBSCAN", "DBSCAN", "KMeans")
        assert cdata["projection_method"] in ("UMAP", "PCA")
        assert cdata["dataset_label"] == "Synthetic demo archive"
        pt0 = cdata["points"][0]
        for key in ("tile_id", "x", "y", "cluster_id", "thumbnail_url"):
            assert key in pt0

        sim_tile = client.get(f"/discovery/similar?tile_id={pt0['tile_id']}&top_k=3")
        assert sim_tile.status_code == 200
        assert len(sim_tile.json()["results"]) >= 1
        assert all(r["tile_id"] != pt0["tile_id"] for r in sim_tile.json()["results"])

        sim_cand = client.get("/discovery/similar?candidate_id=cand_p1&top_k=3")
        assert sim_cand.status_code == 200
        assert sim_cand.json()["source_type"] == "candidate"
        assert len(sim_cand.json()["results"]) >= 1

        assert client.get("/discovery/similar").status_code == 400
        assert client.get("/discovery/similar?candidate_id=missing").status_code == 404


def test_review_audit_append_only_undo_and_restart_persistence(tmp_path: Path) -> None:
    env = _build_fixture_env(tmp_path)
    with _make_app(env) as client:
        r_reject = client.post(
            "/review/cand_p2",
            json={"decision": "reject", "note": "Shadow edge on road boundary"},
        )
        assert r_reject.status_code == 200
        rj_data = r_reject.json()
        assert rj_data["status"] == "rejected"
        audit_entry = rj_data["audit_entry"]
        assert audit_entry["decision"] == "reject"
        assert audit_entry["note"] == "Shadow edge on road boundary"
        assert "model_versions" in audit_entry["payload"]
        assert "thresholds" in audit_entry["payload"]
        assert "config_hash" in audit_entry["payload"]
        assert "timestamp" in audit_entry["payload"]

        # Verify UPDATE and DELETE on audit_log fail via SQLite triggers
        conn = get_connection(env["db_path"])
        try:
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                conn.execute("UPDATE audit_log SET actor = 'tamper' WHERE id = ?", (audit_entry["id"],))
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                conn.execute("DELETE FROM audit_log WHERE id = ?", (audit_entry["id"],))
        finally:
            conn.close()

    # Simulate application restart by creating a brand-new FastAPI instance against the same SQLite DB
    with _make_app(env) as restarted_client:
        q_resp = restarted_client.get("/review/queue").json()
        pending_ids = [item["id"] for item in q_resp["items"]]
        assert "cand_p2" not in pending_ids

        c_detail = restarted_client.get("/change/candidates/cand_p2").json()
        assert c_detail["status"] == "rejected"
        assert c_detail["notes"] == "Shadow edge on road boundary"

        logs_before_undo = restarted_client.get("/audit/logs?candidate_id=cand_p2").json()
        assert logs_before_undo["count"] == 1

        # Undo creates a NEW append-only audit row and restores candidate status to pending
        undo_resp = restarted_client.post(
            "/review/cand_p2",
            json={"decision": "undo", "note": "Re-open for second look"},
        )
        assert undo_resp.status_code == 200
        assert undo_resp.json()["status"] == "pending"

        logs_after_undo = restarted_client.get("/audit/logs?candidate_id=cand_p2").json()
        assert logs_after_undo["count"] == 2
        assert logs_after_undo["entries"][0]["event_type"] == "review.undo"
        assert logs_after_undo["entries"][0]["decision"] == "undo"
        assert logs_after_undo["entries"][1]["decision"] == "reject"

        q_after_undo = restarted_client.get("/review/queue").json()
        assert "cand_p2" in [item["id"] for item in q_after_undo["items"]]

        # Audit filtering & provenance
        filtered_reject = restarted_client.get("/audit/logs?decision=reject").json()
        assert filtered_reject["count"] == 1
        prov = restarted_client.get("/audit/provenance").json()
        assert prov["dataset_label"] == "Synthetic demo archive"
        assert prov["embedder"]["tier"] == "tier_c_handcrafted"
        assert prov["change_threshold"]["confidence_threshold"] == 0.42
        assert len(prov["scenes"]) == 4


def test_export_geojson_and_csv(tmp_path: Path) -> None:
    env = _build_fixture_env(tmp_path)
    with _make_app(env) as client:
        client.post("/review/cand_p1", json={"decision": "confirm", "note": "Verified new roof"})
        client.post("/review/cand_p2", json={"decision": "reject", "note": "False edge"})

        geo_resp = client.get("/export?format=geojson")
        assert geo_resp.status_code == 200
        geo = json.loads(geo_resp.text)
        assert geo["type"] == "FeatureCollection"
        assert geo["dataset_label"] == "Synthetic demo archive"
        assert len(geo["features"]) == 4
        props = geo["features"][0]["properties"]
        for col in (
            "candidate_id",
            "change_type",
            "earliest_observation",
            "before_scene_id",
            "source_scene_ids",
            "source_sha256",
            "processing_steps",
            "model_versions",
            "confidence",
            "decision",
            "dataset_label",
        ):
            assert col in props
        assert props["dataset_label"] == "Synthetic demo archive"

        csv_resp = client.get("/export?format=csv")
        assert csv_resp.status_code == 200
        reader = csv.DictReader(io.StringIO(csv_resp.text))
        rows = list(reader)
        assert len(rows) == 4
        expected_cols = {
            "candidate_id",
            "change_type",
            "earliest_observation",
            "before_scene_id",
            "source_scene_ids",
            "source_sha256",
            "processing_steps",
            "model_versions",
            "confidence",
            "decision",
            "dataset_label",
        }
        assert expected_cols.issubset(set(rows[0].keys()))
        by_id = {r["candidate_id"]: r for r in rows}
        assert by_id["cand_p1"]["decision"] == "confirm"
        assert by_id["cand_p2"]["decision"] == "reject"
        assert by_id["cand_p1"]["dataset_label"] == "Synthetic demo archive"

        assert client.get("/export?format=xml").status_code == 400


def test_feedback_reranking_changes_queue_order(tmp_path: Path) -> None:
    env = _build_fixture_env(tmp_path)
    with _make_app(env) as client:
        before = client.get("/review/queue").json()
        assert before["feedback_active"] is False
        before_order = [i["id"] for i in before["items"]]
        # Base order strictly by confidence: p1 (0.78), p2 (0.75), p3 (0.69), p4 (0.64)
        assert before_order == ["cand_p1", "cand_p2", "cand_p3", "cand_p4"]

        # Confirm p4 (water_extent_variation, lowest base conf 0.64)?
        # Even stronger: confirm cand_p1 (construction) & reject cand_p2 (road) -> cand_p3 (construction) overtakes
        # Wait: here confirm p1 (construction, 0.78) and reject cand_p4 (water, 0.64) OR reject cand_p2?
        # Remaining pending after confirming p3? Let's test confirming p1 (construction) vs rejecting p2 (road),
        # or test with remaining candidates cand_p3 (construction, 0.69) vs cand_p2? Wait:
        # Confirming cand_p1 (construction) boosts cand_p3 (construction, base 0.69) ABOVE cand_p2 (road, base 0.75)!
        assert client.post("/review/cand_p1", json={"decision": "confirm"}).status_code == 200
        assert client.post("/review/cand_p4", json={"decision": "reject"}).status_code == 200

        after = client.get("/review/queue").json()
        assert after["feedback_active"] is True
        after_order = [i["id"] for i in after["items"]]
        assert after_order == ["cand_p3", "cand_p2"]
        assert after["items"][0]["base_rank"] > after["items"][0]["rank"]
        assert after["items"][0]["feedback_delta"] != 0.0


def test_real_archive_part6_discovery_and_provenance() -> None:
    """Verify Part 6 discovery clusters and audit provenance on the full Part 1–4 archive."""
    if not get_db_path().is_file() or not CHANGE_THRESHOLD_PATH.is_file():
        pytest.skip("Real archive DB or VAL threshold not present")

    app = create_app(network_checker=lambda: {"status": "OFFLINE"})
    with TestClient(app) as client:
        d_res = client.get("/discovery/clusters")
        assert d_res.status_code == 200
        d_data = d_res.json()
        assert d_data["count"] == 200
        assert d_data["clustering_method"] in ("HDBSCAN", "DBSCAN", "KMeans")
        assert d_data["projection_method"] in ("UMAP", "PCA")
        assert len(d_data["clusters"]) >= 2

        p_res = client.get("/audit/provenance")
        assert p_res.status_code == 200
        p_data = p_res.json()
        assert p_data["dataset_label"] == "Synthetic demo archive"
        assert p_data["scene_count"] == 8
        assert p_data["tile_count"] == 200
