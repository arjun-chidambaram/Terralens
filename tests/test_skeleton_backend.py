"""Tests for the TerraLens backend skeleton, SQLite triggers, and network check."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.db import get_connection, init_db
from backend.main import create_app
from backend.system import check_network_status


def test_network_check_online_and_offline() -> None:
    mock_sock = MagicMock()
    mock_sock.__enter__.return_value = mock_sock
    mock_sock.__exit__.return_value = False

    with patch("backend.system.socket.create_connection", return_value=mock_sock) as conn_fn:
        res = check_network_status(host="1.1.1.1", port=443, timeout=2.0)

    conn_fn.assert_called_once_with(("1.1.1.1", 443), timeout=2.0)
    assert res["status"] == "ONLINE"
    assert res["timeout_seconds"] == 2.0
    assert isinstance(res["latency_ms"], float)

    with patch("backend.system.socket.create_connection", side_effect=TimeoutError("timed out")):
        offline_res = check_network_status(host="1.1.1.1", port=443, timeout=2.0)

    assert offline_res["status"] == "OFFLINE"
    assert offline_res["latency_ms"] is None


def test_sqlite_schema_and_append_only_audit_log(tmp_path: Path) -> None:
    db_path = tmp_path / "test_terralens.db"
    init_db(db_path)

    conn = get_connection(db_path)
    try:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"scenes", "tiles", "change_candidates", "audit_log"}.issubset(tables)

        conn.execute(
            "INSERT INTO audit_log (event_type, actor, entity_type, entity_id, payload_json) "
            "VALUES (?, ?, ?, ?, ?)",
            ("system.test", "pytest", "scene", "sc-1", '{"ok": true}'),
        )
        conn.commit()

        row = conn.execute("SELECT id, event_type FROM audit_log").fetchone()
        assert row is not None
        assert row["event_type"] == "system.test"

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_log SET actor = 'tamper' WHERE id = ?", (row["id"],))

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_log WHERE id = ?", (row["id"],))

        # Foreign key enforcement check
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO tiles (id, scene_id, row_idx, col_idx, x_min, y_min, x_max, y_max) "
                "VALUES ('t1', 'missing-scene', 0, 0, 0.0, 0.0, 1.0, 1.0)"
            )
    finally:
        conn.close()


def test_health_and_system_info_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_test.db"
    fake_checker = lambda: {
        "status": "OFFLINE",
        "checked_at": "2026-12-11T00:00:00+00:00",
        "target": "1.1.1.1:443",
        "timeout_seconds": 2.0,
        "latency_ms": None,
        "detail": "Simulated offline test",
    }
    app = create_app(
        db_path=db_path,
        frontend_dist_dir=tmp_path / "missing_dist",
        network_checker=fake_checker,
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["db_ready"] is True
        assert health_data["network_status"] == "OFFLINE"

        info_resp = client.get("/system/info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert "python_version" in info
        assert info["cpu"]["logical_cores"] >= 1
        assert "ram" in info
        assert info["loaded_models"] == []
        assert info["network_status"] == "OFFLINE"
        assert info["db_ready"] is True


def test_static_frontend_serving_and_spa_fallback(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "fonts").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>TerraLens Shell</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    (dist_dir / "fonts" / "inter.woff2").write_bytes(b"wOF2test")

    app = create_app(
        db_path=tmp_path / "static_test.db",
        frontend_dist_dir=dist_dir,
        network_checker=lambda: {"status": "OFFLINE"},
    )

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "TerraLens Shell" in root_resp.text

        spa_resp = client.get("/change-explorer")
        assert spa_resp.status_code == 200
        assert "TerraLens Shell" in spa_resp.text

        asset_resp = client.get("/assets/app.js")
        assert asset_resp.status_code == 200
        assert "console.log('ok');" in asset_resp.text

        font_resp = client.get("/fonts/inter.woff2")
        assert font_resp.status_code == 200
        assert font_resp.content == b"wOF2test"

        api_404 = client.get("/api/does-not-exist")
        assert api_404.status_code == 404
