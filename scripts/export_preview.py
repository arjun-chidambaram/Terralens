"""Export an offline, read-only static snapshot for the TerraLens web preview (Part 9).

Reads the real local SQLite database, vector index, thumbnails, change media,
and reports/evaluation.json, and writes static JSON + WebP assets to
frontend/public/preview-data/.

Usage:
    .\\.venv\\Scripts\\python.exe scripts/export_preview.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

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
    THUMBNAILS_DIR,
    get_db_path,
)
from backend.main import create_app


DEFAULT_OUT_DIR = ROOT_DIR / "frontend" / "public" / "preview-data"
PRECOMPUTED_QUERIES = [
    "newly built structures near a river",
    "large vehicle concentrations on open ground",
    "water bodies",
    "dense forest",
    "road network",
    "farmland",
]
SNAPSHOT_DESCRIPTION = "Snapshot of results computed offline on the Synthetic demo archive"
MAX_TOTAL_BYTES = 30 * 1024 * 1024


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _downscale_to_webp(src: Path, dst: Path, *, max_px: int, quality: int = 84) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        rgb = img.convert("RGB")
        if max(rgb.width, rgb.height) > max_px:
            rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        rgb.save(dst, format="WEBP", quality=quality, method=6)


def _rewrite_change_media(
    candidate: dict[str, Any],
    *,
    change_media_dir: Path,
    out_media_dir: Path,
    max_media_px: int,
    exported_media: dict[str, str],
) -> None:
    cid = str(candidate["id"])
    for key in ("before_image_url", "after_image_url", "mask_overlay_url"):
        url = candidate.get(key)
        if not isinstance(url, str) or not url:
            continue
        # Expected URL: /change-media/<cid>/<filename>.png
        rel = url.removeprefix("/change-media/").lstrip("/")
        src_path = (change_media_dir / rel).resolve()
        if not src_path.is_file():
            continue
        cache_key = f"{cid}/{src_path.name}"
        if cache_key not in exported_media:
            dst_rel = Path("media") / cid / f"{src_path.stem}.webp"
            dst_path = out_media_dir.parent / dst_rel
            _downscale_to_webp(src_path, dst_path, max_px=max_media_px, quality=84)
            exported_media[cache_key] = f"/preview-data/{dst_rel.as_posix()}"
        candidate[key] = exported_media[cache_key]


def _rewrite_thumbnail_url(
    url: str | None,
    *,
    thumbnails_dir: Path,
    out_dir: Path,
    max_thumb_px: int,
    exported_thumbs: dict[str, str],
) -> str | None:
    if not isinstance(url, str) or not url:
        return url
    rel = url.removeprefix("/thumbnails/").lstrip("/")
    src_path = (thumbnails_dir / rel).resolve()
    if not src_path.is_file():
        return url
    if rel not in exported_thumbs:
        dst_rel = Path("thumbnails") / Path(rel).with_suffix(".webp")
        dst_path = out_dir / dst_rel
        _downscale_to_webp(src_path, dst_path, max_px=max_thumb_px, quality=80)
        exported_thumbs[rel] = f"/preview-data/{dst_rel.as_posix()}"
    return exported_thumbs[rel]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _compute_dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def export_preview_snapshot(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    db_path: Path | None = None,
    eval_report_path: Path = EVAL_REPORT_PATH,
    thumbnails_dir: Path = THUMBNAILS_DIR,
    change_media_dir: Path = CHANGE_MEDIA_DIR,
    index_dir: Path = INDEX_DIR,
    models_dir: Path = MODELS_DIR,
    change_threshold_path: Path = CHANGE_THRESHOLD_PATH,
    max_media_px: int = 512,
    max_thumb_px: int = 192,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    resolved_db = db_path or get_db_path()
    if not resolved_db.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved_db}")
    if not eval_report_path.is_file():
        raise FileNotFoundError(
            f"Evaluation report not found: {eval_report_path}. Run scripts/tasks.py eval first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("media", "thumbnails", "exports"):
        target = out_dir / subdir
        if target.is_dir():
            shutil.rmtree(target)

    # 1. Copy evaluation.json byte-for-byte unchanged
    (out_dir / "evaluation.json").write_bytes(eval_report_path.read_bytes())

    app = create_app(
        db_path=resolved_db,
        frontend_dist_dir=FRONTEND_DIST_DIR,
        models_dir=models_dir,
        index_dir=index_dir,
        thumbnails_dir=thumbnails_dir,
        change_media_dir=change_media_dir,
        change_threshold_path=change_threshold_path,
        eval_report_path=eval_report_path,
        network_checker=lambda: {
            "status": "OFFLINE",
            "detail": SNAPSHOT_DESCRIPTION,
        },
    )

    exported_media: dict[str, str] = {}
    exported_thumbs: dict[str, str] = {}

    with TestClient(app) as client:
        sys_res = client.get("/system/info")
        sys_res.raise_for_status()
        _write_json(out_dir / "system_info.json", sys_res.json())

        ext_res = client.get("/search/extent")
        ext_res.raise_for_status()
        _write_json(out_dir / "search_extent.json", ext_res.json())

        scenes_res = client.get("/change/scenes")
        scenes_res.raise_for_status()
        change_scenes = scenes_res.json()
        _write_json(out_dir / "change_scenes.json", change_scenes)

        cands_res = client.get("/change/candidates?include_suppressed=true")
        cands_res.raise_for_status()
        cands_payload = cands_res.json()
        if cands_payload.get("count", 0) == 0:
            analyze_res = client.post("/change/analyze", json={})
            analyze_res.raise_for_status()
            cands_res = client.get("/change/candidates?include_suppressed=true")
            cands_res.raise_for_status()
            cands_payload = cands_res.json()

        for cand in cands_payload.get("candidates", []):
            _rewrite_change_media(
                cand,
                change_media_dir=change_media_dir,
                out_media_dir=out_dir / "media",
                max_media_px=max_media_px,
                exported_media=exported_media,
            )
        _write_json(out_dir / "change_candidates.json", cands_payload)

        queue_res = client.get("/review/queue")
        queue_res.raise_for_status()
        queue_payload = queue_res.json()
        for item in queue_payload.get("items", []):
            _rewrite_change_media(
                item,
                change_media_dir=change_media_dir,
                out_media_dir=out_dir / "media",
                max_media_px=max_media_px,
                exported_media=exported_media,
            )
        _write_json(out_dir / "review_queue.json", queue_payload)

        disc_res = client.get("/discovery/clusters")
        disc_res.raise_for_status()
        disc_payload = disc_res.json()
        all_tile_ids: list[str] = []
        for pt in disc_payload.get("points", []):
            pt["thumbnail_url"] = _rewrite_thumbnail_url(
                pt.get("thumbnail_url"),
                thumbnails_dir=thumbnails_dir,
                out_dir=out_dir,
                max_thumb_px=max_thumb_px,
                exported_thumbs=exported_thumbs,
            )
            if isinstance(pt.get("tile_id"), str):
                all_tile_ids.append(pt["tile_id"])
        _write_json(out_dir / "discovery_clusters.json", disc_payload)

        discovery_similar_map: dict[str, Any] = {}
        for tid in all_tile_ids:
            sim_res = client.get(f"/discovery/similar?tile_id={tid}&top_k=8")
            sim_res.raise_for_status()
            sim_data = sim_res.json()
            for r in sim_data.get("results", []):
                r["thumbnail_url"] = _rewrite_thumbnail_url(
                    r.get("thumbnail_url"),
                    thumbnails_dir=thumbnails_dir,
                    out_dir=out_dir,
                    max_thumb_px=max_thumb_px,
                    exported_thumbs=exported_thumbs,
                )
            discovery_similar_map[tid] = sim_data
        _write_json(out_dir / "discovery_similar.json", discovery_similar_map)

        audit_res = client.get("/audit/logs?limit=500")
        audit_res.raise_for_status()
        audit_payload = audit_res.json()
        _write_json(out_dir / "audit_logs.json", audit_payload)

        prov_res = client.get("/audit/provenance")
        prov_res.raise_for_status()
        prov_payload = prov_res.json()
        _write_json(out_dir / "audit_provenance.json", prov_payload)

        # Export read-only GeoJSON and CSV snapshots
        exports_dir = out_dir / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        geo_res = client.get("/export?format=geojson")
        geo_res.raise_for_status()
        (exports_dir / "terralens_export.geojson").write_bytes(geo_res.content)
        csv_res = client.get("/export?format=csv")
        csv_res.raise_for_status()
        (exports_dir / "terralens_export.csv").write_bytes(csv_res.content)

        # Precompute the 6 search queries (top 12) + "More like this" for shown tiles
        search_queries_map: dict[str, Any] = {}
        shown_tile_ids: list[str] = []
        seen_tids: set[str] = set()
        for q in PRECOMPUTED_QUERIES:
            q_res = client.post("/search/text", json={"query": q, "top_k": 12})
            q_res.raise_for_status()
            q_data = q_res.json()
            for row in q_data.get("results", []):
                row["thumbnail_url"] = _rewrite_thumbnail_url(
                    row.get("thumbnail_url"),
                    thumbnails_dir=thumbnails_dir,
                    out_dir=out_dir,
                    max_thumb_px=max_thumb_px,
                    exported_thumbs=exported_thumbs,
                )
                tid = row.get("tile_id")
                if isinstance(tid, str) and tid not in seen_tids:
                    seen_tids.add(tid)
                    shown_tile_ids.append(tid)
            search_queries_map[q.lower()] = q_data
        _write_json(out_dir / "search_queries.json", search_queries_map)

        search_similar_map: dict[str, Any] = {}
        for tid in shown_tile_ids:
            m_res = client.post(
                "/search/image",
                json={"tile_id": tid, "top_k": 12, "exclude_self": True},
            )
            m_res.raise_for_status()
            m_data = m_res.json()
            for row in m_data.get("results", []):
                row["thumbnail_url"] = _rewrite_thumbnail_url(
                    row.get("thumbnail_url"),
                    thumbnails_dir=thumbnails_dir,
                    out_dir=out_dir,
                    max_thumb_px=max_thumb_px,
                    exported_thumbs=exported_thumbs,
                )
            search_similar_map[tid] = m_data
        _write_json(out_dir / "search_similar.json", search_similar_map)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    pre_manifest_bytes = _compute_dir_bytes(out_dir)
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "description": SNAPSHOT_DESCRIPTION,
        "dataset_label": "Synthetic demo archive",
        "precomputed_queries": PRECOMPUTED_QUERIES,
        "counts": {
            "scenes": change_scenes.get("count", 0),
            "tiles": sys_res.json().get("tile_count", 0),
            "candidates_reported": cands_payload.get("reported_count", 0),
            "candidates_suppressed": cands_payload.get("suppressed_count", 0),
            "audit_entries": audit_payload.get("count", 0),
            "discovery_points": disc_payload.get("count", 0),
            "search_similar_tiles": len(search_similar_map),
            "discovery_similar_tiles": len(discovery_similar_map),
            "exported_media_files": len(exported_media),
            "exported_thumbnail_files": len(exported_thumbs),
        },
        "total_bytes": pre_manifest_bytes,
        "total_mb": round(pre_manifest_bytes / (1024 * 1024), 3),
    }
    _write_json(manifest_path, manifest)

    # Refresh exact byte total including manifest.json
    total_bytes = _compute_dir_bytes(out_dir)
    manifest["total_bytes"] = total_bytes
    manifest["total_mb"] = round(total_bytes / (1024 * 1024), 3)
    _write_json(manifest_path, manifest)
    total_bytes = _compute_dir_bytes(out_dir)

    if total_bytes > max_total_bytes:
        raise RuntimeError(
            f"Preview snapshot exceeded size limit ({total_bytes} > {max_total_bytes} bytes)"
        )

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export static read-only preview snapshot to frontend/public/preview-data/."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--eval-report", type=Path, default=EVAL_REPORT_PATH)
    parser.add_argument("--max-media-px", type=int, default=512)
    parser.add_argument("--max-thumb-px", type=int, default=192)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = export_preview_snapshot(
        out_dir=args.out,
        db_path=args.db,
        eval_report_path=args.eval_report,
        max_media_px=args.max_media_px,
        max_thumb_px=args.max_thumb_px,
    )
    print(
        f"Exported TerraLens preview snapshot to {args.out} "
        f"({manifest['total_mb']:.3f} MB / {manifest['total_bytes']} bytes)"
    )
    print(json.dumps(manifest["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
