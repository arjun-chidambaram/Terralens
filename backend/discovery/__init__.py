"""Unsupervised discovery clustering, 2D projection, and similarity search."""

from backend.discovery.router import router as discovery_router
from backend.discovery.service import (
    DiscoveryError,
    cluster_embeddings,
    compute_discovery_clusters,
    find_similar_sites,
    project_embeddings_2d,
)

__all__ = [
    "DiscoveryError",
    "cluster_embeddings",
    "compute_discovery_clusters",
    "discovery_router",
    "find_similar_sites",
    "project_embeddings_2d",
]
