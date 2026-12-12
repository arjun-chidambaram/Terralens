"""Tests for TerraLens Part 7: offline evaluation script and /eval/report API."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import DATA_DIR, EVAL_REPORT_PATH, INDEX_DIR, MODELS_DIR, REPORTS_DIR, get_db_path
from backend.main import create_app


def test_eval_report_endpoint_returns_exact_json_and_404_when_missing(tmp_path: Path) -> None:
    missing_report = tmp_path / "missing_eval.json"
    app_missing = create_app(
        db_path=tmp_path / "empty.db",
        frontend_dist_dir=tmp_path / "no_dist",
        models_dir=MODELS_DIR,
        index_dir=INDEX_DIR,
        eval_report_path=missing_report,
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app_missing) as client:
        resp = client.get("/eval/report")
        assert resp.status_code == 404
        assert "Evaluation report not generated yet" in resp.json()["detail"]

    sample_payload = {
        "schema_version": "1.0.0",
        "generated_at": "2026-12-12T00:00:00Z",
        "dataset_label": "Synthetic demo archive",
        "retrieval": {
            "embedder_tier": "tier_c_handcrafted",
            "embedder_model": "handcrafted-spectral-texture-v1",
            "embedding_dim": 64,
            "query_count": 1,
            "macro_avg": {
                "recall_at_1": 0.5,
                "recall_at_5": 1.0,
                "recall_at_10": 1.0,
                "hit_rate_at_1": 1.0,
                "hit_rate_at_5": 1.0,
                "hit_rate_at_10": 1.0,
                "ndcg_at_10": 0.9,
            },
            "per_query": [],
        },
        "change_detection": {"threshold_used": 0.42, "test_split": {}, "ablation": []},
        "system": {"scene_count": 8, "tile_count": 200},
        "honesty_notes": ["Synthetic test payload"],
    }
    sample_path = tmp_path / "evaluation.json"
    sample_path.write_text(json.dumps(sample_payload), encoding="utf-8")

    app_present = create_app(
        db_path=tmp_path / "empty.db",
        frontend_dist_dir=tmp_path / "no_dist",
        models_dir=MODELS_DIR,
        index_dir=INDEX_DIR,
        eval_report_path=sample_path,
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app_present) as client:
        resp = client.get("/eval/report")
        assert resp.status_code == 200
        assert resp.json() == sample_payload


def test_real_evaluation_artifacts_and_endpoint_match_exactly() -> None:
    """Verify reports/evaluation.json & evaluation.md exist and /eval/report returns exact JSON."""
    assert EVAL_REPORT_PATH.is_file(), "Run scripts/tasks.py eval first"
    md_path = REPORTS_DIR / "evaluation.md"
    assert md_path.is_file()

    disk_json = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    assert disk_json["dataset_label"] == "Synthetic demo archive"
    assert len(disk_json["retrieval"]["per_query"]) == 6
    assert disk_json["retrieval"]["embedder_tier"] == "tier_c_handcrafted"
    assert disk_json["change_detection"]["test_split"]["scope"] == "test"
    assert len(disk_json["change_detection"]["ablation"]) == 6
    assert disk_json["system"]["latency_ms"]["text_query_count"] >= 50
    assert disk_json["system"]["latency_ms"]["image_query_count"] >= 50
    assert len(disk_json["honesty_notes"]) >= 5

    app = create_app(
        db_path=get_db_path(),
        frontend_dist_dir=Path("frontend/dist"),
        eval_report_path=EVAL_REPORT_PATH,
        network_checker=lambda: {"status": "OFFLINE"},
    )
    with TestClient(app) as client:
        resp = client.get("/eval/report")
        assert resp.status_code == 200
        assert resp.json() == disk_json
