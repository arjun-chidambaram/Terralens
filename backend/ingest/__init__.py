"""TerraLens offline ingestion, tiling, embedding, and vector indexing."""

from backend.ingest.embedder import (
    TIER_A,
    TIER_B,
    TIER_C,
    HandcraftedEmbedder,
    OpenCLIPFileEmbedder,
    select_embedder,
)
from backend.ingest.index import TierMismatchError, VectorIndex
from backend.ingest.pipeline import run_ingestion
from backend.ingest.reader import SceneData, compute_sha256, read_scene
from backend.ingest.tiler import (
    TILE_OVERLAP_PX,
    TILE_SIZE_PX,
    compute_tile_windows,
    match_part1_cells,
)

__all__ = [
    "HandcraftedEmbedder",
    "OpenCLIPFileEmbedder",
    "SceneData",
    "TIER_A",
    "TIER_B",
    "TIER_C",
    "TILE_OVERLAP_PX",
    "TILE_SIZE_PX",
    "TierMismatchError",
    "VectorIndex",
    "compute_sha256",
    "compute_tile_windows",
    "match_part1_cells",
    "read_scene",
    "run_ingestion",
    "select_embedder",
]
