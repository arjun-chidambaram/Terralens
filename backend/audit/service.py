"""Append-only audit logging (hash-chained) and dataset/model provenance queries."""

from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from backend.change.config import ChangeAnalysisConfig
from backend.config import MODELS_DIR
from backend.db import get_connection, init_db
from backend.ingest.index import INDEX_META_NAME


def _pkg_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not_installed"


def get_library_versions() -> dict[str, str]:
    """Return actual installed runtime versions for provenance tracking."""
    return {
        "python": platform.python_version(),
        "fastapi": _pkg_version("fastapi"),
        "numpy": _pkg_version("numpy"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "scikit_image": _pkg_version("scikit-image"),
        "rasterio": _pkg_version("rasterio"),
        "faiss_cpu": _pkg_version("faiss-cpu"),
        "umap_learn": _pkg_version("umap-learn"),
    }


def compute_config_hash(config_dict: dict[str, Any], threshold_meta: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint of active change config and thresholds."""
    canonical = json.dumps(
        {"config": config_dict, "threshold": threshold_meta},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def append_audit_event(
    db_path: Path,
    *,
    event_type: str,
    actor: str,
    entity_type: str | None,
    entity_id: str | None,
    payload: dict[str, Any],
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Append one hash-chained row into SQLite audit_log (never updates or deletes)."""
    owns_conn = conn is None
    if conn is None:
        init_db(db_path)
        conn = get_connection(db_path)

    try:
        last = conn.execute(
            "SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(last["entry_hash"]) if last and last["entry_hash"] else "GENESIS"
        payload_json = json.dumps(payload, sort_keys=True)
        digest_input = json.dumps(
            {
                "prev_hash": prev_hash,
                "event_type": event_type,
                "actor": actor,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "payload_json": payload_json,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        entry_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
        cur = conn.execute(
            """
            INSERT INTO audit_log (
                event_type, actor, entity_type, entity_id,
                payload_json, prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                actor,
                entity_type,
                entity_id,
                payload_json,
                prev_hash,
                entry_hash,
            ),
        )
        new_id = int(cur.lastrowid)
        if owns_conn:
            conn.commit()
        row = conn.execute(
            "SELECT * FROM audit_log WHERE id = ?", (new_id,)
        ).fetchone()
        return _audit_row_to_dict(row)
    finally:
        if owns_conn:
            conn.close()


def _audit_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if row["payload_json"]:
        try:
            payload = json.loads(row["payload_json"])
        except Exception:
            payload = {}
    return {
        "id": int(row["id"]),
        "created_at": str(row["created_at"]),
        "event_type": str(row["event_type"]),
        "actor": str(row["actor"]),
        "entity_type": row["entity_type"],
        "entity_id": row["entity_id"],
        "decision": payload.get("decision"),
        "note": payload.get("note"),
        "previous_status": payload.get("previous_status"),
        "new_status": payload.get("new_status"),
        "payload": payload,
        "prev_hash": row["prev_hash"],
        "entry_hash": row["entry_hash"],
    }


def query_audit_logs(
    db_path: Path,
    *,
    decision: str | None = None,
    candidate_id: str | None = None,
    event_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Return filterable audit ledger entries (newest first)."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (max(1, min(1000, limit * 3)),)
        ).fetchall()
        scenes_label_row = conn.execute(
            "SELECT source_label, is_synthetic FROM scenes LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    dataset_label = (
        "Synthetic demo archive"
        if not scenes_label_row or scenes_label_row["is_synthetic"]
        else str(scenes_label_row["source_label"] or "Local archive")
    )

    items: list[dict[str, Any]] = []
    for r in rows:
        entry = _audit_row_to_dict(r)
        if candidate_id and entry["entity_id"] != candidate_id:
            continue
        if event_type and entry["event_type"] != event_type:
            continue
        if decision and str(entry.get("decision") or "").lower() != decision.lower():
            continue
        day = entry["created_at"][:10]
        if date_from and day < date_from[:10]:
            continue
        if date_to and day > date_to[:10]:
            continue
        items.append(entry)
        if len(items) >= limit:
            break

    return {
        "count": len(items),
        "dataset_label": dataset_label,
        "entries": items,
    }


def build_provenance_snapshot(
    db_path: Path,
    *,
    embedder_info: dict[str, Any],
    index_dir: Path,
    change_threshold_path: Path,
) -> dict[str, Any]:
    """Build complete dataset, embedder, change config, threshold, and software provenance."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        scene_rows = conn.execute(
            "SELECT id, sensor, captured_at, sha256, is_synthetic, source_label FROM scenes ORDER BY captured_at ASC"
        ).fetchall()
        tile_count = int(conn.execute("SELECT COUNT(*) FROM tiles").fetchone()[0])
        cand_counts = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM change_candidates GROUP BY status"
        ).fetchall()
        audit_count = int(conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0])
    finally:
        conn.close()

    is_synthetic = any(bool(r["is_synthetic"]) for r in scene_rows) or not scene_rows
    dataset_label = "Synthetic demo archive" if is_synthetic else str(
        scene_rows[0]["source_label"] or "Local archive"
    )

    index_meta: dict[str, Any] = {}
    meta_path = index_dir / INDEX_META_NAME
    if meta_path.is_file():
        try:
            index_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            index_meta = {}

    threshold_meta: dict[str, Any] = {}
    if change_threshold_path.is_file():
        try:
            threshold_meta = json.loads(change_threshold_path.read_text(encoding="utf-8"))
        except Exception:
            threshold_meta = {}

    cfg = ChangeAnalysisConfig.from_threshold_file(change_threshold_path)
    cfg_dict = cfg.to_dict()
    config_hash = compute_config_hash(cfg_dict, threshold_meta)

    return {
        "dataset_label": dataset_label,
        "is_synthetic": is_synthetic,
        "scene_count": len(scene_rows),
        "tile_count": tile_count,
        "audit_entry_count": audit_count,
        "candidate_status_counts": {str(r["status"]): int(r["cnt"]) for r in cand_counts},
        "scenes": [
            {
                "scene_id": str(r["id"]),
                "sensor": r["sensor"],
                "captured_at": str(r["captured_at"]),
                "sha256": str(r["sha256"] or ""),
            }
            for r in scene_rows
        ],
        "embedder": embedder_info,
        "vector_index": index_meta,
        "change_config": cfg_dict,
        "change_threshold": {
            "confidence_threshold": cfg.confidence_threshold,
            "target_precision": threshold_meta.get("target_precision"),
            "split_used": threshold_meta.get("split_used"),
            "calibrated_at": threshold_meta.get("calibrated_at"),
        },
        "config_hash": config_hash,
        "models_dir": str(MODELS_DIR.name),
        "library_versions": get_library_versions(),
    }
