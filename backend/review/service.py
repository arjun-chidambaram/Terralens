"""Review queue, Rocchio feedback re-ranking, audited decisions/undo, and export."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.audit.service import (
    append_audit_event,
    compute_config_hash,
    get_library_versions,
)
from backend.change.config import ChangeAnalysisConfig
from backend.change.pipeline import _row_to_dict, sync_decision_in_cache
from backend.db import get_connection, init_db
from backend.ingest.embedder import EmbedderProtocol
from backend.ingest.index import INDEX_META_NAME, VectorIndex


class ReviewError(Exception):
    """Domain error translated cleanly to HTTP status codes in review/export routes."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(pattern="^(confirm|reject|undo)$")
    note: str | None = Field(default=None, max_length=1000)


_SIGNAL_RE = re.compile(r"([a-zA-Z0-9_]+)\s*\(([-+]?\d+(?:\.\d+)?)\)")

_CHANGE_TYPE_ORDER = (
    "construction",
    "clearance",
    "water_extent_variation",
    "road_development",
    "other",
)


def _extract_evidence_vector(cand_dict: dict[str, Any]) -> np.ndarray:
    """Build deterministic spectral/evidence feature vector from candidate explanation."""
    exp = cand_dict.get("explanation") or {}
    parsed: dict[str, float] = {}
    for sig in exp.get("signals_used", []):
        m = _SIGNAL_RE.search(str(sig))
        if m:
            parsed[m.group(1).lower()] = float(m.group(2))

    ndvi = parsed.get("ndvi_delta", 0.0)
    ndwi = parsed.get("ndwi_delta", 0.0)
    bright = parsed.get("brightness_delta", 0.0)
    built = parsed.get("built_up_delta", 0.0)
    emb_dist = parsed.get("embedding_dist", 0.0)
    change_score = float(cand_dict.get("change_score") or 0.0)
    area_norm = min(1.0, float(exp.get("blob_area_px") or 0.0) / 16384.0)

    ctype = str(cand_dict.get("change_type") or "other")
    one_hot = [1.0 if ctype == t else 0.0 for t in _CHANGE_TYPE_ORDER]

    vec = np.asarray(
        [
            ndvi * 2.0,
            ndwi * 2.0,
            bright * 4.0,
            built * 2.0,
            emb_dist * 4.0,
            change_score,
            area_norm,
            *one_hot,
        ],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vec))
    return vec / max(1e-8, norm)


def _load_tile_vectors_map(
    conn: Any,
    candidates: list[dict[str, Any]],
    *,
    index_dir: Path,
    embedder: EmbedderProtocol,
) -> dict[str, np.ndarray]:
    """Load L2-normalized tile embeddings for candidates via VectorIndex when available."""
    meta_path = index_dir / INDEX_META_NAME
    if not meta_path.is_file():
        return {}
    try:
        index = VectorIndex.load(
            index_dir,
            expected_tier=embedder.tier_id,
            expected_dim=embedder.dim,
            expected_model=embedder.model_name,
        )
    except Exception:
        return {}

    tile_ids: dict[str, str] = {}
    for cand in candidates:
        tid = cand.get("after_tile_id") or cand.get("before_tile_id")
        if not tid and cand.get("scene_after_id") and cand.get("cell_id"):
            row = conn.execute(
                "SELECT id FROM tiles WHERE scene_id = ? AND cell_id = ? LIMIT 1",
                (cand["scene_after_id"], cand["cell_id"]),
            ).fetchone()
            if row is not None:
                tid = str(row["id"])
        if tid:
            tile_ids[cand["id"]] = str(tid)

    if not tile_ids:
        return {}

    placeholders = ",".join("?" for _ in tile_ids.values())
    rows = conn.execute(
        f"SELECT id, faiss_id FROM tiles WHERE id IN ({placeholders}) AND faiss_id IS NOT NULL",
        list(tile_ids.values()),
    ).fetchall()
    fid_by_tile = {str(r["id"]): int(r["faiss_id"]) for r in rows}
    if not fid_by_tile:
        return {}

    valid_fids, vecs = index.get_vectors_by_ids(list(fid_by_tile.values()))
    vec_by_fid = {int(fid): vecs[idx] for idx, fid in enumerate(valid_fids.tolist())}

    out: dict[str, np.ndarray] = {}
    for cid, tid in tile_ids.items():
        fid = fid_by_tile.get(tid)
        if fid is not None and fid in vec_by_fid:
            out[cid] = vec_by_fid[fid]
    return out


def _candidate_hybrid_vector(
    cand: dict[str, Any],
    tile_vecs: dict[str, np.ndarray],
    dim: int,
) -> np.ndarray:
    emb = tile_vecs.get(cand["id"])
    if emb is None:
        emb = np.zeros((dim,), dtype=np.float32)
    ev = _extract_evidence_vector(cand)
    combined = np.concatenate([0.55 * emb, 0.45 * ev]).astype(np.float32)
    norm = float(np.linalg.norm(combined))
    return combined / max(1e-8, norm)


def compute_review_queue(
    *,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
) -> dict[str, Any]:
    """Return pending candidates ranked by confidence with Rocchio feedback re-ranking."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM change_candidates WHERE status != 'suppressed' ORDER BY confidence DESC, id ASC"
        ).fetchall()
        scenes_label_row = conn.execute(
            "SELECT source_label, is_synthetic FROM scenes LIMIT 1"
        ).fetchone()
        all_cands = [_row_to_dict(r) for r in rows]
        tile_vecs = _load_tile_vectors_map(
            conn, all_cands, index_dir=index_dir, embedder=embedder
        )
    finally:
        conn.close()

    dataset_label = (
        "Synthetic demo archive"
        if not scenes_label_row or scenes_label_row["is_synthetic"]
        else str(scenes_label_row["source_label"] or "Local archive")
    )

    pending = [c for c in all_cands if c["status"] == "pending"]
    confirmed = [c for c in all_cands if c["status"] == "approved"]
    rejected = [c for c in all_cands if c["status"] == "rejected"]

    # Base ranking strictly by calibrated confidence descending
    base_ordered = sorted(pending, key=lambda c: (-c["confidence"], c["id"]))
    base_rank_map = {c["id"]: idx + 1 for idx, c in enumerate(base_ordered)}

    feedback_active = bool(confirmed or rejected)
    reranked_scores: dict[str, float] = {}

    if feedback_active and pending:
        beta = 1.0
        gamma = 0.85
        proto = np.zeros((embedder.dim + 12,), dtype=np.float32)
        if confirmed:
            pos_mat = np.vstack(
                [_candidate_hybrid_vector(c, tile_vecs, embedder.dim) for c in confirmed]
            )
            proto = proto + beta * pos_mat.mean(axis=0)
        if rejected:
            neg_mat = np.vstack(
                [_candidate_hybrid_vector(c, tile_vecs, embedder.dim) for c in rejected]
            )
            proto = proto - gamma * neg_mat.mean(axis=0)

        p_norm = float(np.linalg.norm(proto))
        if p_norm > 1e-8:
            proto = proto / p_norm

        for cand in pending:
            vec = _candidate_hybrid_vector(cand, tile_vecs, embedder.dim)
            sim = float(np.dot(vec, proto)) if p_norm > 1e-8 else 0.0
            feedback_affinity = 0.5 + 0.5 * float(np.tanh(sim * 2.5))
            blended = 0.55 * float(cand["confidence"]) + 0.45 * feedback_affinity
            reranked_scores[cand["id"]] = round(float(np.clip(blended, 0.0, 0.99)), 4)
    else:
        for cand in pending:
            reranked_scores[cand["id"]] = round(float(cand["confidence"]), 4)

    enriched: list[dict[str, Any]] = []
    for cand in pending:
        base_conf = float(cand["confidence"])
        new_score = reranked_scores[cand["id"]]
        enriched.append(
            {
                **cand,
                "base_confidence": base_conf,
                "reranked_score": new_score,
                "feedback_delta": round(new_score - base_conf, 4),
                "base_rank": base_rank_map[cand["id"]],
            }
        )

    enriched.sort(key=lambda c: (-c["reranked_score"], -c["base_confidence"], c["id"]))
    for idx, item in enumerate(enriched):
        item["rank"] = idx + 1

    # Also surface recently reviewed items so Undo is accessible from the UI
    reviewed_history = [
        {
            **c,
            "decision": "confirm" if c["status"] == "approved" else "reject",
        }
        for c in all_cands
        if c["status"] in ("approved", "rejected")
    ]

    return {
        "count": len(enriched),
        "dataset_label": dataset_label,
        "feedback_active": feedback_active,
        "feedback_method": "rocchio_hybrid",
        "confirmed_count": len(confirmed),
        "rejected_count": len(rejected),
        "items": enriched,
        "reviewed_items": reviewed_history,
    }


def submit_review_decision(
    candidate_id: str,
    *,
    decision: str,
    note: str | None,
    db_path: Path,
    embedder_info: dict[str, Any],
    change_threshold_path: Path,
) -> dict[str, Any]:
    """Update candidate decision in SQLite and record an append-only audit entry."""
    init_db(db_path)
    threshold_meta: dict[str, Any] = {}
    if change_threshold_path.is_file():
        try:
            threshold_meta = json.loads(
                change_threshold_path.read_text(encoding="utf-8")
            )
        except Exception:
            threshold_meta = {}
    cfg = ChangeAnalysisConfig.from_threshold_file(change_threshold_path)
    cfg_dict = cfg.to_dict()
    config_hash = compute_config_hash(cfg_dict, threshold_meta)
    model_versions = {
        "embedder_tier": embedder_info.get("tier"),
        "embedder_model": embedder_info.get("model_name"),
        "embedder_dim": embedder_info.get("dim"),
        **get_library_versions(),
    }

    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM change_candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
        if row is None:
            raise ReviewError(
                f"Change candidate not found: {candidate_id}",
                status_code=404,
            )

        current_status = str(row["status"])
        current_note = row["notes"]
        cleaned_note = note.strip() if isinstance(note, str) and note.strip() else None

        reverted_audit_id: int | None = None
        if decision == "confirm":
            new_status = "approved"
            new_note = cleaned_note
            event_type = "review.decision"
        elif decision == "reject":
            new_status = "rejected"
            new_note = cleaned_note
            event_type = "review.decision"
        elif decision == "undo":
            prev_event = conn.execute(
                """
                SELECT id, payload_json
                FROM audit_log
                WHERE entity_id = ?
                  AND event_type IN ('review.decision', 'review.undo')
                ORDER BY id DESC
                LIMIT 1
                """,
                (candidate_id,),
            ).fetchone()
            if prev_event is None:
                raise ReviewError(
                    f"No prior review decision to undo for candidate {candidate_id}.",
                    status_code=400,
                )
            reverted_audit_id = int(prev_event["id"])
            prev_payload = json.loads(prev_event["payload_json"] or "{}")
            restored_status = str(prev_payload.get("previous_status") or "pending")
            if restored_status not in ("pending", "approved", "rejected", "needs_review", "suppressed"):
                restored_status = "pending"
            new_status = restored_status
            new_note = prev_payload.get("previous_note")
            event_type = "review.undo"
        else:
            raise ReviewError(f"Unsupported review decision: {decision}", status_code=400)

        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            UPDATE change_candidates
            SET status = ?, notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_status, new_note, now_iso, candidate_id),
        )

        audit_payload = {
            "timestamp": now_iso,
            "decision": decision,
            "previous_status": current_status,
            "new_status": new_status,
            "previous_note": current_note,
            "note": cleaned_note if decision != "undo" else (cleaned_note or "Undo previous decision"),
            "reverted_audit_id": reverted_audit_id,
            "change_type": row["change_type"],
            "confidence": float(row["confidence"]),
            "model_versions": model_versions,
            "thresholds": {
                "confidence_threshold": cfg.confidence_threshold,
                "target_precision": threshold_meta.get("target_precision"),
                "split_used": threshold_meta.get("split_used"),
            },
            "config_hash": config_hash,
        }
        audit_entry = append_audit_event(
            db_path,
            event_type=event_type,
            actor="analyst",
            entity_type="change_candidate",
            entity_id=candidate_id,
            payload=audit_payload,
            conn=conn,
        )
        conn.commit()
        updated_row = conn.execute(
            "SELECT * FROM change_candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
    finally:
        conn.close()

    sync_decision_in_cache(candidate_id, status=new_status, notes=new_note)
    return {
        "candidate": _row_to_dict(updated_row),
        "decision": decision,
        "status": new_status,
        "audit_entry": audit_entry,
    }


def build_export_payload(
    *,
    db_path: Path,
    fmt: str,
    embedder_info: dict[str, Any],
    change_threshold_path: Path,
    include_suppressed: bool = False,
) -> tuple[str, str, str]:
    """Generate GeoJSON or CSV export string with full provenance; return (content, media_type, filename)."""
    cleaned_fmt = fmt.strip().lower()
    if cleaned_fmt not in ("geojson", "csv"):
        raise ReviewError("format must be 'geojson' or 'csv'.", status_code=400)

    init_db(db_path)
    threshold_meta: dict[str, Any] = {}
    if change_threshold_path.is_file():
        try:
            threshold_meta = json.loads(
                change_threshold_path.read_text(encoding="utf-8")
            )
        except Exception:
            threshold_meta = {}
    cfg = ChangeAnalysisConfig.from_threshold_file(change_threshold_path)
    config_hash = compute_config_hash(cfg.to_dict(), threshold_meta)
    model_versions = {
        "embedder_tier": embedder_info.get("tier"),
        "embedder_model": embedder_info.get("model_name"),
        **get_library_versions(),
    }

    conn = get_connection(db_path)
    try:
        scene_rows = conn.execute(
            "SELECT id, sha256, captured_at, is_synthetic, source_label FROM scenes ORDER BY captured_at ASC"
        ).fetchall()
        sql = "SELECT * FROM change_candidates"
        if not include_suppressed:
            sql += " WHERE status != 'suppressed'"
        sql += " ORDER BY confidence DESC, id ASC"
        cand_rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    is_synthetic = any(bool(r["is_synthetic"]) for r in scene_rows) or not scene_rows
    dataset_label = (
        "Synthetic demo archive"
        if is_synthetic
        else str(scene_rows[0]["source_label"] or "Local archive")
    )
    sha_by_scene = {str(r["id"]): str(r["sha256"] or "") for r in scene_rows}
    ordered_scenes = [str(r["id"]) for r in scene_rows]

    decision_label_map = {
        "approved": "confirm",
        "rejected": "reject",
        "pending": "pending",
        "needs_review": "needs_review",
        "suppressed": "auto-suppressed",
    }

    records: list[dict[str, Any]] = []
    for row in cand_rows:
        item = _row_to_dict(row)
        b_sid = str(item.get("scene_before_id") or "")
        a_sid = str(item.get("scene_after_id") or "")
        # Source scene IDs include the chronological archive window between before & after scenes (inclusive)
        if b_sid in ordered_scenes and a_sid in ordered_scenes:
            i0 = ordered_scenes.index(b_sid)
            i1 = ordered_scenes.index(a_sid)
            lo, hi = min(i0, i1), max(i0, i1)
            src_scenes = ordered_scenes[lo : hi + 1]
        else:
            src_scenes = [s for s in (b_sid, a_sid) if s]
        src_shas = [sha_by_scene[s] for s in src_scenes if s in sha_by_scene]

        exp = item.get("explanation") or {}
        records.append(
            {
                "candidate_id": item["id"],
                "cell_id": item["cell_id"],
                "change_type": item["change_type"],
                "earliest_observation": item["after_date"],
                "before_date": item["before_date"],
                "before_scene_id": b_sid,
                "after_scene_id": a_sid,
                "source_scene_ids": src_scenes,
                "source_sha256": src_shas,
                "processing_steps": exp.get("processing_steps", []),
                "model_versions": model_versions,
                "confidence": round(float(item["confidence"]), 4),
                "decision": decision_label_map.get(item["status"], item["status"]),
                "status": item["status"],
                "note": item.get("notes") or "",
                "config_hash": config_hash,
                "dataset_label": dataset_label,
                "geometry": item.get("geometry"),
                "bbox": item.get("bbox"),
            }
        )

    if cleaned_fmt == "geojson":
        features: list[dict[str, Any]] = []
        for rec in records:
            geom = rec["geometry"]
            if not geom and rec["bbox"] and len(rec["bbox"]) == 4:
                w, s, e, n = rec["bbox"]
                geom = {
                    "type": "Polygon",
                    "coordinates": [[[w, n], [e, n], [e, s], [w, s], [w, n]]],
                }
            props = {k: v for k, v in rec.items() if k != "geometry"}
            features.append(
                {
                    "type": "Feature",
                    "id": rec["candidate_id"],
                    "geometry": geom,
                    "properties": props,
                }
            )
        collection = {
            "type": "FeatureCollection",
            "name": "TerraLens Change Candidates Export",
            "dataset_label": dataset_label,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "count": len(features),
            "features": features,
        }
        return (
            json.dumps(collection, indent=2),
            "application/geo+json",
            "terralens_export.geojson",
        )

    fieldnames = [
        "candidate_id",
        "cell_id",
        "change_type",
        "earliest_observation",
        "before_date",
        "before_scene_id",
        "after_scene_id",
        "source_scene_ids",
        "source_sha256",
        "processing_steps",
        "model_versions",
        "confidence",
        "decision",
        "note",
        "config_hash",
        "dataset_label",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for rec in records:
        writer.writerow(
            {
                "candidate_id": rec["candidate_id"],
                "cell_id": rec["cell_id"],
                "change_type": rec["change_type"],
                "earliest_observation": rec["earliest_observation"],
                "before_date": rec["before_date"],
                "before_scene_id": rec["before_scene_id"],
                "after_scene_id": rec["after_scene_id"],
                "source_scene_ids": json.dumps(rec["source_scene_ids"]),
                "source_sha256": json.dumps(rec["source_sha256"]),
                "processing_steps": json.dumps(rec["processing_steps"]),
                "model_versions": json.dumps(rec["model_versions"]),
                "confidence": rec["confidence"],
                "decision": rec["decision"],
                "note": rec["note"],
                "config_hash": rec["config_hash"],
                "dataset_label": rec["dataset_label"],
            }
        )
    return buf.getvalue(), "text/csv", "terralens_export.csv"
