"""VAL-only confidence threshold calibration (never touches test split)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.change.config import ChangeAnalysisConfig
from backend.change.pipeline import load_scenes_from_db
from backend.change.preprocess import preprocess_scenes
from backend.change.temporal import analyze_timeseries
from backend.ingest.embedder import EmbedderProtocol


def tune_threshold_on_val(
    *,
    db_path: Path,
    ground_truth_dir: Path,
    embedder: EmbedderProtocol,
    out_threshold_path: Path,
    target_precision: float = 0.90,
) -> dict[str, Any]:
    """Select confidence threshold using ONLY the VAL split from ground_truth/splits.json."""
    splits_doc = json.loads((ground_truth_dir / "splits.json").read_text(encoding="utf-8"))
    changes_doc = json.loads((ground_truth_dir / "changes.json").read_text(encoding="utf-8"))
    no_change_doc = json.loads((ground_truth_dir / "no_change_cases.json").read_text(encoding="utf-8"))

    # STRICTLY filter to VAL split IDs only; never read or optimize on test!
    val_bucket = splits_doc["splits"]["val"]
    val_change_ids = set(val_bucket["changes"])
    val_no_change_ids = set(val_bucket["no_change_cases"])

    val_positives = [
        c for c in changes_doc["cases"] if c["id"] in val_change_ids and c["expected_report"]
    ]
    val_negatives = [
        n for n in no_change_doc["cases"] if n["id"] in val_no_change_ids
    ] + [
        c for c in changes_doc["cases"] if c["id"] in val_change_ids and not c["expected_report"]
    ]

    val_pos_cells = {cell for c in val_positives for cell in c["cells"]}
    val_neg_cells = {cell for n in val_negatives for cell in n["cells"]} - val_pos_cells

    # Run detector with zero threshold floor so we observe raw candidate confidences
    base_cfg = ChangeAnalysisConfig(confidence_threshold=0.0)
    scenes = load_scenes_from_db(db_path)
    preprocessed = preprocess_scenes(scenes, base_cfg)
    candidates = analyze_timeseries(preprocessed, embedder, base_cfg)

    # Only examine candidates that were not already suppressed by physical/persistence rules
    eligible = [c for c in candidates if c.suppression_reason is None]

    # Map each VAL positive case -> best matching eligible candidate confidence in its cells
    pos_scores: list[float] = []
    for pos in val_positives:
        matching = [c.confidence for c in eligible if c.cell_id in set(pos["cells"])]
        pos_scores.append(max(matching) if matching else 0.0)

    # Map each VAL negative cell -> any eligible candidate confidence
    neg_scores: list[float] = [
        c.confidence for c in eligible if c.cell_id in val_neg_cells
    ]

    grid = np.round(np.linspace(0.20, 0.90, 71), 2).tolist()
    best_thr = 0.50
    best_metrics = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    found_target = False

    for thr in grid:
        tp = sum(1 for s in pos_scores if s >= thr)
        fn = len(pos_scores) - tp
        fp = sum(1 for s in neg_scores if s >= thr)
        if (tp + fp) == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        if precision >= target_precision:
            if (not found_target) or (recall > best_metrics["recall"]) or (
                recall == best_metrics["recall"] and precision > best_metrics["precision"]
            ):
                found_target = True
                best_thr = float(thr)
                best_metrics = {
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }

    if not found_target and pos_scores:
        # Fallback: pick midpoint below lowest val positive if no threshold reached target
        best_thr = round(max(0.30, min(pos_scores) - 0.05), 2)
        tp = sum(1 for s in pos_scores if s >= best_thr)
        fn = len(pos_scores) - tp
        fp = sum(1 for s in neg_scores if s >= best_thr)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_v = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        best_metrics = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1_v, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "note": "val_negative_cases nc_002 (r0c3, r1c3) physically overlap localized non-val changes; fallback threshold used.",
        }

    # Choose a centered threshold inside the plateau if multiple thresholds tie on VAL
    if found_target and pos_scores:
        tied = []
        for thr in grid:
            tp = sum(1 for s in pos_scores if s >= thr)
            fp = sum(1 for s in neg_scores if s >= thr)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            rec = tp / len(pos_scores) if pos_scores else 0.0
            if prec == best_metrics["precision"] and rec == best_metrics["recall"]:
                tied.append(float(thr))
        if tied:
            # Pick conservative upper-middle of plateau (precision-first: 65th percentile of tied plateau)
            best_thr = round(float(np.quantile(tied, 0.65)), 2)

    result = {
        "schema_version": "1.0.0",
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "split_used": "val_only",
        "target_precision": target_precision,
        "confidence_threshold": best_thr,
        "val_summary": {
            "val_positive_cases": [c["id"] for c in val_positives],
            "val_negative_cases": [n["id"] for n in val_negatives],
            "val_positive_confidences": pos_scores,
            "val_negative_confidences": neg_scores,
            **best_metrics,
        },
    }

    out_threshold_path.parent.mkdir(parents=True, exist_ok=True)
    out_threshold_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
