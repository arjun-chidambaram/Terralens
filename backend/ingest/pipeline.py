"""Full and incremental ingestion pipelines for TerraLens."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.db import get_connection, init_db
from backend.ingest.embedder import EmbedderProtocol, select_embedder
from backend.ingest.index import (
    FAISS_FILE_NAME,
    INDEX_META_NAME,
    NUMPY_FILE_NAME,
    VectorIndex,
)
from backend.ingest.reader import SceneData, compute_sha256, read_scene
from backend.ingest.tiler import (
    TILE_OVERLAP_PX,
    TILE_SIZE_PX,
    compute_geo_bounds_and_footprint,
    compute_tile_windows,
    compute_valid_and_cloud_fractions,
    match_part1_cells,
    save_tile_thumbnail,
)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(int(p.stat().st_size) for p in path.rglob("*") if p.is_file())


def _db_size_bytes(db_path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.is_file():
            total += int(p.stat().st_size)
    return total


def _discover_scene_entries(
    scenes_dir: Path,
    explicit_paths: list[Path] | None = None,
) -> list[tuple[Path, dict[str, Any] | None]]:
    if explicit_paths is not None:
        return [(p.resolve(), None) for p in explicit_paths]

    manifest_path = scenes_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries: list[tuple[Path, dict[str, Any] | None]] = []
        data_root = scenes_dir.parent
        for item in manifest.get("scenes", []):
            rel = Path(item["path"])
            candidate = data_root / rel
            if not candidate.is_file():
                candidate = scenes_dir / rel.name
            entries.append((candidate.resolve(), item))
        return entries

    tifs = sorted(
        list(scenes_dir.glob("*.tif")) + list(scenes_dir.glob("*.tiff"))
    )
    return [(p.resolve(), None) for p in tifs]


def _ingest_single_scene(
    scene: SceneData,
    *,
    conn: Any,
    embedder: EmbedderProtocol,
    thumbnails_dir: Path,
    next_faiss_id: int,
    tile_size: int = TILE_SIZE_PX,
    overlap: int = TILE_OVERLAP_PX,
) -> tuple[list[int], list[np.ndarray], int]:
    is_synthetic = 1 if scene.dataset == "Synthetic demo archive" else 0
    bounds_list = list(scene.bounds)
    conn.execute(
        """
        INSERT INTO scenes (
            id, name, sensor, captured_at, crs, bounds_json,
            width_px, height_px, bands, file_path, sha256,
            is_synthetic, source_label, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            scene.scene_id,
            scene.name,
            scene.sensor,
            scene.captured_at,
            scene.crs,
            json.dumps(bounds_list),
            scene.width,
            scene.height,
            scene.bands,
            scene.path.as_posix(),
            scene.sha256,
            is_synthetic,
            scene.dataset,
            json.dumps({"bands": scene.bands, "nodata": scene.nodata}),
        ),
    )

    windows = compute_tile_windows(
        scene.width, scene.height, tile_size=tile_size, overlap=overlap
    )
    faiss_ids: list[int] = []
    vectors: list[np.ndarray] = []
    fid = next_faiss_id

    for r_idx, c_idx, x0, y0, x1, y1 in windows:
        tile_id = f"{scene.scene_id}_r{r_idx:02d}c{c_idx:02d}"
        tile_arr = scene.array[:, y0:y1, x0:x1]
        cell_id, cells = match_part1_cells(x0, y0, x1, y1)
        geo_bounds, footprint = compute_geo_bounds_and_footprint(
            scene.transform, x0, y0, x1, y1
        )
        valid_frac, cloud_frac = compute_valid_and_cloud_fractions(
            tile_arr, nodata=scene.nodata
        )

        thumb_path = thumbnails_dir / scene.scene_id / f"{tile_id}.png"
        save_tile_thumbnail(tile_arr, thumb_path)

        vec = embedder.embed_tile(tile_arr)

        conn.execute(
            """
            INSERT INTO tiles (
                id, scene_id, row_idx, col_idx,
                px_x_min, px_y_min, px_x_max, px_y_max,
                cell_id, cells_json, crs,
                x_min, y_min, x_max, y_max,
                footprint_json, captured_at, sensor,
                valid_pixel_fraction, cloud_fraction, source_sha256,
                thumbnail_path, file_path,
                embedding_model, embedding_tier, embedding_dim, faiss_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tile_id,
                scene.scene_id,
                r_idx,
                c_idx,
                x0,
                y0,
                x1,
                y1,
                cell_id,
                json.dumps(cells),
                scene.crs,
                geo_bounds[0],
                geo_bounds[1],
                geo_bounds[2],
                geo_bounds[3],
                json.dumps(footprint),
                scene.captured_at,
                scene.sensor,
                valid_frac,
                cloud_frac,
                scene.sha256,
                thumb_path.as_posix(),
                thumb_path.as_posix(),
                embedder.model_name,
                embedder.tier_id,
                embedder.dim,
                fid,
            ),
        )
        faiss_ids.append(fid)
        vectors.append(vec)
        fid += 1

    return faiss_ids, vectors, fid


def run_ingestion(
    *,
    scenes_dir: Path,
    db_path: Path,
    thumbnails_dir: Path,
    index_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    explicit_scene_paths: list[Path] | None = None,
    rebuild: bool = True,
    index_backend: str | None = None,
    embedder: EmbedderProtocol | None = None,
) -> dict[str, Any]:
    """Run full or incremental scene ingestion, tiling, embedding, and indexing."""
    t0 = time.perf_counter()
    init_db(db_path)
    active_embedder = embedder or select_embedder(models_dir)

    entries = _discover_scene_entries(scenes_dir, explicit_paths=explicit_scene_paths)

    conn = get_connection(db_path)
    try:
        if rebuild:
            thumbnails_dir.mkdir(parents=True, exist_ok=True)
            index_dir.mkdir(parents=True, exist_ok=True)
            for idx_file in (FAISS_FILE_NAME, NUMPY_FILE_NAME, INDEX_META_NAME):
                p = index_dir / idx_file
                if p.is_file():
                    p.unlink()
            conn.execute("DELETE FROM tiles;")
            conn.execute("DELETE FROM scenes;")
            vector_index = VectorIndex(
                index_dir=index_dir,
                embedder_tier=active_embedder.tier_id,
                embedder_model=active_embedder.model_name,
                dim=active_embedder.dim,
                backend=index_backend,
            )
            index_rebuilt = True
            existing_hashes: set[str] = set()
            next_faiss_id = 1
        else:
            meta_file = index_dir / INDEX_META_NAME
            if meta_file.is_file():
                vector_index = VectorIndex.load(
                    index_dir,
                    expected_tier=active_embedder.tier_id,
                    expected_dim=active_embedder.dim,
                    expected_model=active_embedder.model_name,
                )
            else:
                vector_index = VectorIndex(
                    index_dir=index_dir,
                    embedder_tier=active_embedder.tier_id,
                    embedder_model=active_embedder.model_name,
                    dim=active_embedder.dim,
                    backend=index_backend,
                )
            index_rebuilt = False
            existing_hashes = {
                str(row["sha256"])
                for row in conn.execute(
                    "SELECT sha256 FROM scenes WHERE sha256 IS NOT NULL"
                ).fetchall()
            }
            max_id = conn.execute("SELECT COALESCE(MAX(faiss_id), 0) FROM tiles").fetchone()[0]
            next_faiss_id = int(max_id) + 1

        ingested_scene_ids: list[str] = []
        skipped_scene_ids: list[str] = []
        all_new_ids: list[int] = []
        all_new_vecs: list[np.ndarray] = []

        for tif_path, manifest_entry in entries:
            if not tif_path.is_file():
                raise FileNotFoundError(f"Scene file not found: {tif_path}")
            sha = compute_sha256(tif_path)
            if not rebuild and sha in existing_hashes:
                skipped_id = (manifest_entry or {}).get("id") or tif_path.stem
                skipped_scene_ids.append(str(skipped_id))
                continue

            scene = read_scene(tif_path, manifest_entry=manifest_entry)
            new_ids, new_vecs, next_faiss_id = _ingest_single_scene(
                scene,
                conn=conn,
                embedder=active_embedder,
                thumbnails_dir=thumbnails_dir,
                next_faiss_id=next_faiss_id,
            )
            existing_hashes.add(scene.sha256)
            ingested_scene_ids.append(scene.scene_id)
            all_new_ids.extend(new_ids)
            all_new_vecs.extend(new_vecs)

        if all_new_ids:
            vec_matrix = np.vstack(all_new_vecs).astype(np.float32)
            vector_index.add(
                all_new_ids,
                vec_matrix,
                embedder_tier=active_embedder.tier_id,
                embedder_model=active_embedder.model_name,
            )

        index_stats = vector_index.save()

        scene_count = int(conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0])
        tile_count = int(conn.execute("SELECT COUNT(*) FROM tiles").fetchone()[0])

        conn.execute(
            """
            INSERT INTO audit_log (event_type, actor, entity_type, entity_id, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "ingest.full" if rebuild else "ingest.incremental",
                "scripts.ingest",
                "index",
                active_embedder.tier_id,
                json.dumps(
                    {
                        "ingested_scenes": ingested_scene_ids,
                        "skipped_scenes": skipped_scene_ids,
                        "added_tiles": len(all_new_ids),
                        "total_tiles": tile_count,
                        "index_rebuilt": index_rebuilt,
                    }
                ),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    elapsed_s = round(time.perf_counter() - t0, 3)

    sqlite_bytes = _db_size_bytes(db_path)
    thumb_bytes = _dir_size_bytes(thumbnails_dir)
    idx_bytes = int(index_stats["index_bytes"])
    scenes_bytes = _dir_size_bytes(scenes_dir)

    build_stats = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "full_build" if rebuild else "incremental",
        "index_rebuilt": index_rebuilt,
        "build_time_seconds": elapsed_s,
        "scene_count": scene_count,
        "tile_count": tile_count,
        "added_scenes": len(ingested_scene_ids),
        "skipped_scenes": len(skipped_scene_ids),
        "added_tiles": len(all_new_ids),
        "ingested_scene_ids": ingested_scene_ids,
        "skipped_scene_ids": skipped_scene_ids,
        "embedder": active_embedder.info(),
        "index": index_stats,
        "storage_bytes": {
            "sqlite_db_bytes": sqlite_bytes,
            "thumbnails_bytes": thumb_bytes,
            "index_bytes": idx_bytes,
            "scenes_bytes": scenes_bytes,
            "total_ingest_artifacts_bytes": sqlite_bytes + thumb_bytes + idx_bytes,
            "total_archive_and_artifacts_bytes": sqlite_bytes + thumb_bytes + idx_bytes + scenes_bytes,
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "build_stats.json").write_text(
        json.dumps(build_stats, indent=2), encoding="utf-8"
    )
    return build_stats
