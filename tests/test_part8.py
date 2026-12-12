"""Tests for Part 8: offline selftest, socket blocking, dist external-URL scan, and frontend demo."""

from __future__ import annotations

import socket
import tempfile
from pathlib import Path

import pytest

from backend.config import FRONTEND_DIST_DIR
from scripts.selftest import (
    OutboundNetworkBlockedError,
    install_outbound_network_blocker,
    scan_frontend_dist_for_external_urls,
)


def test_outbound_network_blocker_blocks_external_and_allows_loopback() -> None:
    attempts, restore = install_outbound_network_blocker()
    try:
        with pytest.raises(OutboundNetworkBlockedError):
            socket.create_connection(("1.1.1.1", 80), timeout=0.5)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(OutboundNetworkBlockedError):
                sock.connect(("8.8.8.8", 53))
            with pytest.raises(OutboundNetworkBlockedError):
                sock.connect_ex(("example.com", 443))
        finally:
            sock.close()

        assert len(attempts) == 3
    finally:
        restore()


def test_frontend_dist_contains_no_unexpected_external_urls() -> None:
    result = scan_frontend_dist_for_external_urls(FRONTEND_DIST_DIR)
    assert result["passed"] is True, f"Unexpected external URLs: {result['unexpected_urls']}"
    assert result["unexpected_urls"] == []


def test_external_url_scanner_catches_injected_cdn_reference() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "index.html").write_text(
            '<html><head><link href="https://fonts.googleapis.com/css2?family=Inter" rel="stylesheet"></head></html>',
            encoding="utf-8",
        )
        res = scan_frontend_dist_for_external_urls(root)
        assert res["passed"] is False
        assert any("fonts.googleapis.com" in item for item in res["unexpected_urls"])


def test_external_url_scanner_allows_localhost_and_w3_xml_namespaces() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "app.js").write_text(
            'const ns = "http://www.w3.org/2000/svg"; const api = "http://127.0.0.1:8000/health";',
            encoding="utf-8",
        )
        res = scan_frontend_dist_for_external_urls(root)
        assert res["passed"] is True
        assert res["unexpected_urls"] == []


def test_readme_documents_setup_limitations_and_demo_script() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "```mermaid" in readme
    assert "HONEST LIMITATIONS" in readme
    assert "DEMO SCRIPT" in readme
    assert "scripts/tasks.py" in readme
    assert "scripts/ingest_new.py" in readme
    assert "scripts/selftest.py" in readme
