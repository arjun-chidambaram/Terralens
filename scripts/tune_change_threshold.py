"""Calibrate the change confidence threshold strictly on the VAL split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.change.threshold import tune_threshold_on_val
from backend.config import CHANGE_THRESHOLD_PATH, DATA_DIR, MODELS_DIR, get_db_path
from backend.ingest.embedder import select_embedder


def main() -> int:
    embedder = select_embedder(MODELS_DIR)
    res = tune_threshold_on_val(
        db_path=get_db_path(),
        ground_truth_dir=DATA_DIR / "ground_truth",
        embedder=embedder,
        out_threshold_path=CHANGE_THRESHOLD_PATH,
        target_precision=0.90,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
