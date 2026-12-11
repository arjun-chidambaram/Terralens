"""Incremental scene ingestion CLI for TerraLens (skips ingested sha256, no index rebuild)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import (
    INDEX_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SCENES_DIR,
    THUMBNAILS_DIR,
    get_db_path,
)
from backend.ingest.pipeline import run_ingestion


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally ingest new GeoTIFF scenes without rebuilding the index."
    )
    parser.add_argument(
        "--scenes",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit GeoTIFF paths; defaults to scanning --scenes-dir.",
    )
    parser.add_argument("--scenes-dir", type=Path, default=SCENES_DIR)
    parser.add_argument("--db", type=Path, default=get_db_path())
    parser.add_argument("--thumbnails-dir", type=Path, default=THUMBNAILS_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    stats = run_ingestion(
        scenes_dir=args.scenes_dir,
        db_path=args.db,
        thumbnails_dir=args.thumbnails_dir,
        index_dir=args.index_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        explicit_scene_paths=args.scenes,
        rebuild=False,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
