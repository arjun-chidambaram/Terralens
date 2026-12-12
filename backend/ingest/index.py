"""Persistent vector index (FAISS HNSW with NumPy cosine fallback) for TerraLens."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback tested explicitly
    faiss = None  # type: ignore[assignment]


INDEX_META_NAME = "index_meta.json"
FAISS_FILE_NAME = "tiles.faiss"
NUMPY_FILE_NAME = "tiles_vectors.npz"


class TierMismatchError(ValueError):
    """Raised when attempting to mix embeddings from different embedder tiers."""


class VectorIndex:
    """Cosine-similarity vector index with strict embedder-tier enforcement."""

    def __init__(
        self,
        *,
        index_dir: Path,
        embedder_tier: str,
        embedder_model: str,
        dim: int,
        backend: str | None = None,
        hnsw_m: int = 32,
        ef_search: int = 64,
    ) -> None:
        self.index_dir = index_dir
        self.embedder_tier = embedder_tier
        self.embedder_model = embedder_model
        self.dim = int(dim)
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search

        if backend is None:
            self.backend = "faiss_hnsw" if faiss is not None else "numpy_cosine"
        else:
            if backend == "faiss_hnsw" and faiss is None:
                self.backend = "numpy_cosine"
            else:
                self.backend = backend

        self._faiss_index: Any = None
        self._np_ids = np.empty((0,), dtype=np.int64)
        self._np_vectors = np.empty((0, self.dim), dtype=np.float32)

        if self.backend == "faiss_hnsw":
            base = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            base.hnsw.efSearch = self.ef_search
            self._faiss_index = faiss.IndexIDMap2(base)

    @property
    def ntotal(self) -> int:
        if self.backend == "faiss_hnsw":
            return int(self._faiss_index.ntotal)
        return int(self._np_ids.shape[0])

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms <= 1e-12, 1.0, norms)
        return np.ascontiguousarray(arr / norms, dtype=np.float32)

    def assert_compatible(
        self,
        *,
        embedder_tier: str,
        dim: int,
        embedder_model: str | None = None,
    ) -> None:
        if embedder_tier != self.embedder_tier or int(dim) != self.dim:
            raise TierMismatchError(
                f"Refusing to mix embedder tiers in one index: "
                f"index uses ({self.embedder_tier}, dim={self.dim}), "
                f"got ({embedder_tier}, dim={dim})."
            )
        if embedder_model is not None and embedder_model != self.embedder_model:
            raise TierMismatchError(
                f"Refusing to mix embedder models in one index: "
                f"index uses {self.embedder_model}, got {embedder_model}."
            )

    def add(
        self,
        ids: np.ndarray | list[int],
        vectors: np.ndarray,
        *,
        embedder_tier: str,
        embedder_model: str | None = None,
    ) -> int:
        """Append vectors with int64 IDs without rebuilding existing graph nodes."""
        vec_arr = self._normalize(vectors)
        self.assert_compatible(
            embedder_tier=embedder_tier,
            dim=vec_arr.shape[1],
            embedder_model=embedder_model,
        )
        id_arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int64))
        if id_arr.shape[0] != vec_arr.shape[0]:
            raise ValueError("ids and vectors must have the same length")
        if id_arr.shape[0] == 0:
            return 0

        if self.backend == "faiss_hnsw":
            self._faiss_index.add_with_ids(vec_arr, id_arr)
        else:
            if self._np_ids.size == 0:
                self._np_ids = id_arr
                self._np_vectors = vec_arr
            else:
                self._np_ids = np.concatenate([self._np_ids, id_arr])
                self._np_vectors = np.vstack([self._np_vectors, vec_arr])
        return int(id_arr.shape[0])

    def search(self, query_vector: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        """Return top-k (faiss_id, cosine_similarity) sorted descending."""
        if self.ntotal == 0:
            return []
        q = self._normalize(query_vector)
        if q.shape[1] != self.dim:
            raise TierMismatchError(
                f"Query dimension {q.shape[1]} does not match index dimension {self.dim}."
            )
        top_k = min(max(1, k), self.ntotal)

        if self.backend == "faiss_hnsw":
            # Ensure efSearch on inner HNSW index when loaded from disk
            inner = faiss.downcast_index(self._faiss_index.index)
            if hasattr(inner, "hnsw"):
                inner.hnsw.efSearch = max(self.ef_search, top_k)
            scores, ids = self._faiss_index.search(q, top_k)
            results: list[tuple[int, float]] = []
            for fid, score in zip(ids[0].tolist(), scores[0].tolist()):
                if fid >= 0:
                    results.append((int(fid), float(score)))
            return results

        sims = (self._np_vectors @ q[0]).astype(np.float32)
        order = np.argsort(-sims)[:top_k]
        return [(int(self._np_ids[i]), float(sims[i])) for i in order]

    def get_vectors_by_ids(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct L2-normalized vectors for the requested faiss_ids."""
        if not ids or self.ntotal == 0:
            return np.empty((0,), dtype=np.int64), np.empty((0, self.dim), dtype=np.float32)

        valid_ids: list[int] = []
        vectors: list[np.ndarray] = []

        if self.backend == "faiss_hnsw":
            for fid in ids:
                try:
                    vec = np.asarray(self._faiss_index.reconstruct(int(fid)), dtype=np.float32)
                except RuntimeError:
                    continue
                valid_ids.append(int(fid))
                vectors.append(vec)
        else:
            pos_by_id = {int(fid): idx for idx, fid in enumerate(self._np_ids.tolist())}
            for fid in ids:
                idx = pos_by_id.get(int(fid))
                if idx is not None:
                    valid_ids.append(int(fid))
                    vectors.append(self._np_vectors[idx])

        if not valid_ids:
            return np.empty((0,), dtype=np.int64), np.empty((0, self.dim), dtype=np.float32)
        return (
            np.asarray(valid_ids, dtype=np.int64),
            self._normalize(np.vstack(vectors)),
        )

    def save(self) -> dict[str, Any]:
        """Persist index and metadata to index_dir and return size stats."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.index_dir / INDEX_META_NAME

        if self.backend == "faiss_hnsw":
            data_path = self.index_dir / FAISS_FILE_NAME
            faiss.write_index(self._faiss_index, str(data_path))
        else:
            data_path = self.index_dir / NUMPY_FILE_NAME
            np.savez(data_path, ids=self._np_ids, vectors=self._np_vectors)

        meta = {
            "embedder_tier": self.embedder_tier,
            "embedder_model": self.embedder_model,
            "embedding_dim": self.dim,
            "backend": self.backend,
            "ntotal": self.ntotal,
            "hnsw_m": self.hnsw_m,
            "ef_search": self.ef_search,
            "index_file": data_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        index_bytes = data_path.stat().st_size + meta_path.stat().st_size
        return {
            **meta,
            "index_bytes": index_bytes,
            "index_path": str(data_path),
        }

    @classmethod
    def load(
        cls,
        index_dir: Path,
        *,
        expected_tier: str | None = None,
        expected_dim: int | None = None,
        expected_model: str | None = None,
    ) -> "VectorIndex":
        """Load an existing index from disk, enforcing embedder tier compatibility."""
        meta_path = index_dir / INDEX_META_NAME
        if not meta_path.is_file():
            raise FileNotFoundError(f"Index metadata not found at {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        instance = cls(
            index_dir=index_dir,
            embedder_tier=meta["embedder_tier"],
            embedder_model=meta["embedder_model"],
            dim=int(meta["embedding_dim"]),
            backend=meta["backend"],
            hnsw_m=int(meta.get("hnsw_m", 32)),
            ef_search=int(meta.get("ef_search", 64)),
        )
        if expected_tier is not None and expected_dim is not None:
            instance.assert_compatible(
                embedder_tier=expected_tier,
                dim=expected_dim,
                embedder_model=expected_model,
            )

        data_path = index_dir / meta["index_file"]
        if instance.backend == "faiss_hnsw":
            if faiss is None:
                raise RuntimeError("FAISS index found on disk, but faiss-cpu is not installed.")
            instance._faiss_index = faiss.read_index(str(data_path))
        else:
            loaded = np.load(data_path)
            instance._np_ids = loaded["ids"].astype(np.int64)
            instance._np_vectors = loaded["vectors"].astype(np.float32)

        return instance
