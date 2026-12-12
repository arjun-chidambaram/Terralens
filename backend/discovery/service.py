"""Tile embedding clustering (HDBSCAN -> DBSCAN -> KMeans) and 2D projection (UMAP -> PCA)."""

from __future__ import annotations

import copy
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA

from backend.db import get_connection, init_db
from backend.ingest.embedder import EmbedderProtocol
from backend.ingest.index import INDEX_META_NAME, TierMismatchError, VectorIndex


try:  # Optional dependency per offline fallback policy
    import umap  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    umap = None  # type: ignore[assignment]


class DiscoveryError(Exception):
    """Domain error translated cleanly to HTTP status codes in discovery routes."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


_DISCOVERY_CACHE_LOCK = threading.Lock()
_DISCOVERY_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def cluster_embeddings(
    vectors: np.ndarray,
    *,
    force_method: str | None = None,
) -> tuple[np.ndarray, str]:
    """Cluster normalized embeddings via HDBSCAN with DBSCAN and KMeans fallbacks."""
    n = int(vectors.shape[0])
    if n == 0:
        return np.empty((0,), dtype=int), "none"
    if n == 1:
        return np.array([0], dtype=int), "single_point"

    def _run_hdbscan() -> np.ndarray:
        min_cs = max(2, min(6, n // 12 if n >= 24 else 2))
        model = HDBSCAN(min_cluster_size=min_cs, min_samples=max(2, min_cs - 1), metric="euclidean")
        return np.asarray(model.fit_predict(vectors), dtype=int)

    def _run_dbscan() -> np.ndarray:
        min_s = max(2, min(4, n // 15 if n >= 30 else 2))
        # Cosine distance on L2-normalized vectors maps to euclidean^2 / 2
        for eps in (0.32, 0.45, 0.60, 0.78):
            labels = np.asarray(DBSCAN(eps=eps, min_samples=min_s, metric="euclidean").fit_predict(vectors), dtype=int)
            non_noise = {int(c) for c in labels if c >= 0}
            if len(non_noise) >= 2:
                return labels
        return np.asarray(DBSCAN(eps=0.50, min_samples=min_s, metric="euclidean").fit_predict(vectors), dtype=int)

    def _run_kmeans() -> np.ndarray:
        k = max(2, min(6, n // 10 if n >= 20 else min(3, n)))
        return np.asarray(
            KMeans(n_clusters=k, n_init="auto", random_state=42).fit_predict(vectors),
            dtype=int,
        )

    if force_method == "DBSCAN":
        labels = _run_dbscan()
        non_noise = {int(c) for c in labels if c >= 0}
        if len(non_noise) >= 1:
            return labels, "DBSCAN"
        return _run_kmeans(), "KMeans"

    if force_method == "KMeans":
        return _run_kmeans(), "KMeans"

    try:
        labels = _run_hdbscan()
        non_noise = {int(c) for c in labels if c >= 0}
        noise_frac = float(np.mean(labels == -1))
        if len(non_noise) >= 2 and noise_frac < 0.85:
            return labels, "HDBSCAN"
    except Exception:
        pass

    try:
        labels = _run_dbscan()
        non_noise = {int(c) for c in labels if c >= 0}
        noise_frac = float(np.mean(labels == -1))
        if len(non_noise) >= 2 and noise_frac < 0.85:
            return labels, "DBSCAN"
    except Exception:
        pass

    return _run_kmeans(), "KMeans"


def project_embeddings_2d(
    vectors: np.ndarray,
    *,
    force_method: str | None = None,
) -> tuple[np.ndarray, str]:
    """Project vectors to 2D via UMAP if installed, otherwise deterministic PCA."""
    n = int(vectors.shape[0])
    if n == 0:
        return np.empty((0, 2), dtype=np.float32), "none"
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32), "PCA"

    if force_method != "PCA" and umap is not None and n >= 6:
        try:
            n_neighbors = max(2, min(15, n - 1))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.12,
                random_state=42,
            )
            coords = np.asarray(reducer.fit_transform(vectors), dtype=np.float32)
            return coords, "UMAP"
        except Exception:
            pass

    n_comp = min(2, vectors.shape[0], vectors.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    proj = np.asarray(pca.fit_transform(vectors), dtype=np.float32)
    if proj.shape[1] < 2:
        padded = np.zeros((proj.shape[0], 2), dtype=np.float32)
        padded[:, : proj.shape[1]] = proj
        proj = padded
    return proj, "PCA"


def _load_index(index_dir: Path, embedder: EmbedderProtocol) -> VectorIndex:
    meta_path = index_dir / INDEX_META_NAME
    if not meta_path.is_file():
        raise DiscoveryError(
            "Vector index not found. Run scripts/ingest.py first.",
            status_code=503,
        )
    try:
        return VectorIndex.load(
            index_dir,
            expected_tier=embedder.tier_id,
            expected_dim=embedder.dim,
            expected_model=embedder.model_name,
        )
    except TierMismatchError as exc:
        raise DiscoveryError(str(exc), status_code=409) from exc


def compute_discovery_clusters(
    *,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
    scene_id: str | None = None,
    sensor: str | None = None,
    force_cluster_method: str | None = None,
    force_projection_method: str | None = None,
) -> dict[str, Any]:
    """Compute clustered 2D embedding map across indexed tiles."""
    init_db(db_path)
    index = _load_index(index_dir, embedder)
    cache_key = (
        str(db_path.resolve()),
        str(index_dir.resolve()),
        index.ntotal,
        scene_id or None,
        sensor or None,
        force_cluster_method or None,
        force_projection_method or None,
    )
    with _DISCOVERY_CACHE_LOCK:
        cached = _DISCOVERY_CACHE.get(cache_key)
    if cached is not None:
        return copy.deepcopy(cached)

    conn = get_connection(db_path)
    try:
        sql = """
            SELECT
                t.id AS tile_id,
                t.scene_id AS scene_id,
                t.cell_id AS cell_id,
                t.faiss_id AS faiss_id,
                t.captured_at AS captured_at,
                t.sensor AS sensor,
                t.cloud_fraction AS cloud_fraction,
                t.x_min AS x_min, t.y_min AS y_min, t.x_max AS x_max, t.y_max AS y_max,
                s.is_synthetic AS is_synthetic,
                s.source_label AS source_label
            FROM tiles t
            JOIN scenes s ON s.id = t.scene_id
            WHERE t.faiss_id IS NOT NULL
        """
        params: list[Any] = []
        if scene_id:
            sql += " AND t.scene_id = ?"
            params.append(scene_id)
        if sensor:
            sql += " AND t.sensor = ?"
            params.append(sensor)
        sql += " ORDER BY t.captured_at ASC, t.id ASC"
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    if not rows:
        return {
            "count": 0,
            "clustering_method": "none",
            "projection_method": "none",
            "embedder_tier": embedder.tier_id,
            "dataset_label": "Synthetic demo archive",
            "clusters": [],
            "points": [],
        }

    is_synthetic = any(bool(r["is_synthetic"]) for r in rows)
    dataset_label = (
        "Synthetic demo archive"
        if is_synthetic
        else str(rows[0]["source_label"] or "Local archive")
    )

    fid_to_row = {int(r["faiss_id"]): r for r in rows}
    valid_ids, vectors = index.get_vectors_by_ids(list(fid_to_row.keys()))
    ordered_rows = [fid_to_row[int(fid)] for fid in valid_ids.tolist()]

    labels, cluster_method = cluster_embeddings(
        vectors, force_method=force_cluster_method
    )
    coords_2d, proj_method = project_embeddings_2d(
        vectors, force_method=force_projection_method
    )

    cluster_buckets: dict[int, list[Any]] = {}
    points: list[dict[str, Any]] = []
    for idx, row in enumerate(ordered_rows):
        cid = int(labels[idx])
        c_label = "Outlier / noise" if cid < 0 else f"Cluster {cid + 1}"
        cluster_buckets.setdefault(cid, []).append(row)
        tid = str(row["tile_id"])
        sid = str(row["scene_id"])
        points.append(
            {
                "tile_id": tid,
                "scene_id": sid,
                "cell_id": str(row["cell_id"]),
                "x": round(float(coords_2d[idx, 0]), 4),
                "y": round(float(coords_2d[idx, 1]), 4),
                "cluster_id": cid,
                "cluster_label": c_label,
                "thumbnail_url": f"/thumbnails/{sid}/{tid}.png",
                "sensor": str(row["sensor"] or "Unknown"),
                "captured_at": str(row["captured_at"]),
                "cloud_fraction": round(float(row["cloud_fraction"]), 4),
                "bounds": [
                    float(row["x_min"]),
                    float(row["y_min"]),
                    float(row["x_max"]),
                    float(row["y_max"]),
                ],
            }
        )

    clusters_summary: list[dict[str, Any]] = []
    for cid in sorted(cluster_buckets.keys(), key=lambda k: (k < 0, k)):
        group = cluster_buckets[cid]
        sensors = Counter(str(r["sensor"] or "Unknown") for r in group)
        cells = Counter(str(r["cell_id"]) for r in group)
        clusters_summary.append(
            {
                "cluster_id": cid,
                "label": "Outlier / noise" if cid < 0 else f"Cluster {cid + 1}",
                "count": len(group),
                "dominant_sensor": sensors.most_common(1)[0][0],
                "top_cell": cells.most_common(1)[0][0],
            }
        )

    result = {
        "count": len(points),
        "clustering_method": cluster_method,
        "projection_method": proj_method,
        "embedder_tier": embedder.tier_id,
        "dataset_label": dataset_label,
        "clusters": clusters_summary,
        "points": points,
    }
    with _DISCOVERY_CACHE_LOCK:
        _DISCOVERY_CACHE[cache_key] = copy.deepcopy(result)
    return result


def find_similar_sites(
    *,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
    tile_id: str | None = None,
    candidate_id: str | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Find visually & semantically similar archive tiles for a tile_id or candidate_id."""
    if not tile_id and not candidate_id:
        raise DiscoveryError("Provide either tile_id or candidate_id.", status_code=400)

    init_db(db_path)
    index = _load_index(index_dir, embedder)
    conn = get_connection(db_path)
    try:
        resolved_tile_id = tile_id
        source_type = "tile"
        source_id = tile_id or ""

        if candidate_id:
            source_type = "candidate"
            source_id = candidate_id
            cand = conn.execute(
                "SELECT id, after_tile_id, before_tile_id, scene_after_id, cell_id FROM change_candidates WHERE id = ?",
                (candidate_id,),
            ).fetchone()
            if cand is None:
                raise DiscoveryError(
                    f"Change candidate not found: {candidate_id}",
                    status_code=404,
                )
            resolved_tile_id = cand["after_tile_id"] or cand["before_tile_id"]
            if not resolved_tile_id and cand["scene_after_id"] and cand["cell_id"]:
                t_fallback = conn.execute(
                    "SELECT id FROM tiles WHERE scene_id = ? AND cell_id = ? LIMIT 1",
                    (cand["scene_after_id"], cand["cell_id"]),
                ).fetchone()
                if t_fallback is not None:
                    resolved_tile_id = str(t_fallback["id"])

        if not resolved_tile_id:
            raise DiscoveryError(
                "No indexed tile associated with the requested item.",
                status_code=404,
            )

        q_row = conn.execute(
            "SELECT id, scene_id, cell_id, faiss_id FROM tiles WHERE id = ?",
            (resolved_tile_id,),
        ).fetchone()
        if q_row is None or q_row["faiss_id"] is None:
            raise DiscoveryError(f"Tile not found in index: {resolved_tile_id}", status_code=404)

        q_fid = int(q_row["faiss_id"])
        found_ids, vecs = index.get_vectors_by_ids([q_fid])
        if found_ids.size == 0:
            raise DiscoveryError(
                f"Embedding vector missing for tile: {resolved_tile_id}",
                status_code=404,
            )

        hits = index.search(vecs[0], k=min(index.ntotal, top_k + 8))
        hit_fids = [fid for fid, _ in hits if fid != q_fid]
        if not hit_fids:
            return {
                "source_type": source_type,
                "source_id": source_id,
                "reference_tile_id": resolved_tile_id,
                "dataset_label": "Synthetic demo archive",
                "results": [],
            }

        placeholders = ",".join("?" for _ in hit_fids)
        rows = conn.execute(
            f"""
            SELECT
                t.id AS tile_id,
                t.scene_id AS scene_id,
                t.cell_id AS cell_id,
                t.faiss_id AS faiss_id,
                t.captured_at AS captured_at,
                t.sensor AS sensor,
                t.cloud_fraction AS cloud_fraction,
                t.x_min AS x_min, t.y_min AS y_min, t.x_max AS x_max, t.y_max AS y_max,
                s.is_synthetic AS is_synthetic,
                s.source_label AS source_label
            FROM tiles t
            JOIN scenes s ON s.id = t.scene_id
            WHERE t.faiss_id IN ({placeholders})
            """,
            hit_fids,
        ).fetchall()
    finally:
        conn.close()

    by_fid = {int(r["faiss_id"]): r for r in rows}
    is_synthetic = any(bool(r["is_synthetic"]) for r in rows) or not rows
    dataset_label = (
        "Synthetic demo archive"
        if is_synthetic
        else str(rows[0]["source_label"] or "Local archive")
    )

    results: list[dict[str, Any]] = []
    for fid, score in hits:
        if fid == q_fid:
            continue
        row = by_fid.get(fid)
        if row is None:
            continue
        tid = str(row["tile_id"])
        sid = str(row["scene_id"])
        results.append(
            {
                "tile_id": tid,
                "scene_id": sid,
                "cell_id": str(row["cell_id"]),
                "score": round(float(score), 6),
                "thumbnail_url": f"/thumbnails/{sid}/{tid}.png",
                "captured_at": str(row["captured_at"]),
                "sensor": str(row["sensor"] or "Unknown"),
                "cloud_fraction": round(float(row["cloud_fraction"]), 4),
                "bounds": [
                    float(row["x_min"]),
                    float(row["y_min"]),
                    float(row["x_max"]),
                    float(row["y_max"]),
                ],
            }
        )
        if len(results) >= top_k:
            break

    return {
        "source_type": source_type,
        "source_id": source_id,
        "reference_tile_id": resolved_tile_id,
        "dataset_label": dataset_label,
        "results": results,
    }
