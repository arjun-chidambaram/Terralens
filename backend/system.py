"""System inspection and startup network connectivity check for TerraLens."""

from __future__ import annotations

import os
import platform
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import (
    NETWORK_CHECK_HOST,
    NETWORK_CHECK_PORT,
    NETWORK_CHECK_TIMEOUT_S,
)
from backend.db import check_db_ready, get_archive_counts

try:
    import psutil
except ImportError:  # pragma: no cover - fallback when psutil is absent
    psutil = None  # type: ignore[assignment]


def check_network_status(
    host: str = NETWORK_CHECK_HOST,
    port: int = NETWORK_CHECK_PORT,
    timeout: float = NETWORK_CHECK_TIMEOUT_S,
) -> dict[str, Any]:
    """Perform one bounded TCP probe to determine honest OFFLINE/ONLINE status."""
    checked_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "status": "ONLINE",
            "checked_at": checked_at,
            "target": f"{host}:{port}",
            "timeout_seconds": timeout,
            "latency_ms": latency_ms,
            "detail": "External probe succeeded; runtime network remains unused by app.",
        }
    except OSError as exc:
        return {
            "status": "OFFLINE",
            "checked_at": checked_at,
            "target": f"{host}:{port}",
            "timeout_seconds": timeout,
            "latency_ms": None,
            "detail": f"Probe unreachable ({type(exc).__name__}).",
        }


def get_cpu_info() -> dict[str, Any]:
    """Return CPU core counts and current utilization when psutil is available."""
    logical = os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) if psutil is not None else None
    percent = psutil.cpu_percent(interval=None) if psutil is not None else None
    return {
        "architecture": platform.machine() or "unknown",
        "logical_cores": logical,
        "physical_cores": physical,
        "percent": percent,
    }


def get_ram_info() -> dict[str, Any]:
    """Return host RAM statistics in megabytes."""
    if psutil is not None:
        vm = psutil.virtual_memory()
        return {
            "total_mb": round(vm.total / (1024 * 1024), 1),
            "available_mb": round(vm.available / (1024 * 1024), 1),
            "used_mb": round(vm.used / (1024 * 1024), 1),
            "percent": vm.percent,
        }
    return {
        "total_mb": None,
        "available_mb": None,
        "used_mb": None,
        "percent": None,
    }


def is_hosted_demo() -> bool:
    """Return True only when running inside a hosted live demo container."""
    return os.environ.get("TERRALENS_HOSTED_DEMO", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def build_system_info(
    *,
    db_path: Path,
    network_check: dict[str, Any],
    loaded_models: list[dict[str, Any]] | None = None,
    embedder_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the /system/info payload."""
    counts = get_archive_counts(db_path)
    emb = embedder_info or {}
    return {
        "service": "TerraLens",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu": get_cpu_info(),
        "ram": get_ram_info(),
        "loaded_models": loaded_models if loaded_models is not None else [],
        "active_embedder_tier": emb.get("tier", "unknown"),
        "embedder": emb,
        "scene_count": counts["scene_count"],
        "tile_count": counts["tile_count"],
        "network_status": network_check.get("status", "OFFLINE"),
        "network_check": network_check,
        "db_ready": check_db_ready(db_path),
        "hosted_demo": is_hosted_demo(),
    }
