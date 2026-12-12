"""End-to-end offline evaluation script for TerraLens (Part 7).

Usage:
    .venv\\Scripts\\python.exe scripts/evaluate.py
    .venv\\Scripts\\python.exe scripts/tasks.py eval
"""

from __future__ import annotations

import gc
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

from backend.change.config import ChangeAnalysisConfig
from backend.change.pipeline import (
    clear_analyze_cache,
    format_candidate_summary,
    run_change_analysis,
)
from backend.change.preprocess import preprocess_scenes
from backend.change.temporal import analyze_timeseries
from backend.config import (
    CHANGE_THRESHOLD_PATH,
    DATA_DIR,
    INDEX_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    get_db_path,
)
from backend.db import get_connection
from backend.ingest.embedder import EmbedderProtocol, select_embedder
from backend.ingest.reader import read_scene
from backend.retrieval.service import TextSearchRequest, search_by_text, search_by_tile_id


def _dcg_at_k(relevances: list[int], k: int) -> float:
    score = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if rel > 0:
            score += ((2 ** int(rel)) - 1.0) / math.log2(idx + 2.0)
    return score


def evaluate_retrieval(
    *,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
    gt_dir: Path,
) -> dict[str, Any]:
    """Evaluate Recall@1/5/10 and nDCG@10 across all queries in retrieval_relevance.json."""
    rel_doc = json.loads((gt_dir / "retrieval_relevance.json").read_text(encoding="utf-8"))
    queries = rel_doc.get("queries", [])

    conn = get_connection(db_path)
    try:
        tile_rows = conn.execute(
            "SELECT id, scene_id, cell_id FROM tiles ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    per_query: list[dict[str, Any]] = []
    for q_entry in queries:
        query_text = str(q_entry["query"])
        grade_map: dict[tuple[str, str], int] = {}
        for rc in q_entry.get("relevant_cells", []):
            cid = str(rc["cell_id"])
            default_rel = int(rc.get("relevance", 1))
            per_scene = rc.get("per_scene_relevance") or {}
            for sid in rc.get("scene_ids", []):
                grade_map[(str(sid), cid)] = int(per_scene.get(sid, default_rel))

        # Ideal relevance ordering over every indexed tile in SQLite
        all_grades = sorted(
            [grade_map.get((str(r["scene_id"]), str(r["cell_id"])), 0) for r in tile_rows],
            reverse=True,
        )
        total_relevant = sum(1 for g in all_grades if g > 0)
        idcg10 = _dcg_at_k(all_grades, 10)

        res = search_by_text(
            TextSearchRequest(query=query_text, top_k=10),
            db_path=db_path,
            index_dir=index_dir,
            embedder=embedder,
        )
        hits = res.get("results", [])
        hit_grades = [
            grade_map.get((str(h["scene_id"]), str(h["cell_id"])), 0) for h in hits
        ]

        hits_1 = sum(1 for g in hit_grades[:1] if g > 0)
        hits_5 = sum(1 for g in hit_grades[:5] if g > 0)
        hits_10 = sum(1 for g in hit_grades[:10] if g > 0)
        denom = max(1, total_relevant)

        dcg10 = _dcg_at_k(hit_grades, 10)
        ndcg10 = (dcg10 / idcg10) if idcg10 > 0 else 0.0

        per_query.append(
            {
                "query": query_text,
                "total_relevant": total_relevant,
                "hits_at_1": hits_1,
                "hits_at_5": hits_5,
                "hits_at_10": hits_10,
                "recall_at_1": round(hits_1 / denom, 4),
                "recall_at_5": round(hits_5 / denom, 4),
                "recall_at_10": round(hits_10 / denom, 4),
                "hit_rate_at_1": 1.0 if hits_1 > 0 else 0.0,
                "hit_rate_at_5": 1.0 if hits_5 > 0 else 0.0,
                "hit_rate_at_10": 1.0 if hits_10 > 0 else 0.0,
                "ndcg_at_10": round(ndcg10, 4),
                "top_hit_cell": hits[0]["cell_id"] if hits else None,
                "top_hit_score": round(float(hits[0]["score"]), 4) if hits else None,
            }
        )

    n_q = max(1, len(per_query))
    emb_info = embedder.info()
    return {
        "embedder_tier": emb_info["tier"],
        "embedder_model": emb_info["model_name"],
        "embedding_dim": emb_info["dim"],
        "query_count": len(per_query),
        "macro_avg": {
            "recall_at_1": round(sum(p["recall_at_1"] for p in per_query) / n_q, 4),
            "recall_at_5": round(sum(p["recall_at_5"] for p in per_query) / n_q, 4),
            "recall_at_10": round(sum(p["recall_at_10"] for p in per_query) / n_q, 4),
            "hit_rate_at_1": round(sum(p["hit_rate_at_1"] for p in per_query) / n_q, 4),
            "hit_rate_at_5": round(sum(p["hit_rate_at_5"] for p in per_query) / n_q, 4),
            "hit_rate_at_10": round(sum(p["hit_rate_at_10"] for p in per_query) / n_q, 4),
            "ndcg_at_10": round(sum(p["ndcg_at_10"] for p in per_query) / n_q, 4),
        },
        "per_query": per_query,
    }


def _bbox_intersection_area(a: list[float], b: list[float]) -> float:
    w = max(a[0], b[0])
    s = max(a[1], b[1])
    e = min(a[2], b[2])
    n = min(a[3], b[3])
    if e <= w or n <= s:
        return 0.0
    return float((e - w) * (n - s))


def _evaluate_region_level(
    *,
    candidates: list[dict[str, Any]],
    changes_gt: list[dict[str, Any]],
    no_change_gt: list[dict[str, Any]],
    scene_index_by_id: dict[str, int],
    scene_dt_by_id: dict[str, datetime],
    split_filter: str | None,
) -> dict[str, Any]:
    """Region-level evaluation using ground-truth geo_bbox and valid time window."""
    reported = [c for c in candidates if c["status"] != "suppressed"]

    all_pos = [c for c in changes_gt if c["expected_report"]]
    if split_filter is None:
        eval_pos = list(all_pos)
        eval_neg_changes = [c for c in changes_gt if not c["expected_report"]]
        eval_no_change = list(no_change_gt)
    else:
        eval_pos = [c for c in all_pos if c["split"] == split_filter]
        eval_neg_changes = [
            c for c in changes_gt if (not c["expected_report"]) and c["split"] == split_filter
        ]
        eval_no_change = [n for n in no_change_gt if n["split"] == split_filter]

    eval_pos_ids = {c["id"] for c in eval_pos}

    matched_pos_by_id: dict[str, list[dict[str, Any]]] = {cid: [] for cid in eval_pos_ids}
    false_alarm_cands: list[dict[str, Any]] = []
    excluded_other_split_tp = 0

    for cand in reported:
        cand_bbox = cand.get("bbox")
        after_sid = str(cand.get("scene_after_id") or "")
        cand_idx = scene_index_by_id.get(after_sid, -1)

        if not cand_bbox or len(cand_bbox) != 4:
            false_alarm_cands.append(cand)
            continue

        # Find all archive expected-true changes whose region + time window overlap this candidate
        overlapping_pos = [
            chg
            for chg in all_pos
            if _bbox_intersection_area(cand_bbox, chg["geo_bbox"]) > 0.0
            and cand_idx >= int(chg["onset_acquisition"])
        ]

        if overlapping_pos:
            # Prefer exact split/cell match when breaking ties
            best = max(
                overlapping_pos,
                key=lambda chg: (
                    cand.get("cell_id") in set(chg.get("cells", [])),
                    _bbox_intersection_area(cand_bbox, chg["geo_bbox"]),
                ),
            )
            if best["id"] in eval_pos_ids:
                matched_pos_by_id[best["id"]].append(cand)
            else:
                # Matched a valid train/val ground-truth change (neither TP nor FP for TEST split)
                excluded_other_split_tp += 1
        else:
            false_alarm_cands.append(cand)

    tp = sum(1 for cands in matched_pos_by_id.values() if len(cands) > 0)
    total_pos = len(eval_pos)
    fn = total_pos - tp
    fp = len(false_alarm_cands)
    total_neg_cases = len(eval_neg_changes) + len(eval_no_change)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if total_pos == 0 else 0.0)
    recall = (tp / total_pos) if total_pos > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    false_discovery_rate = (fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    false_alarm_rate_neg = (fp / total_neg_cases) if total_neg_cases > 0 else 0.0

    # Match details (type accuracy + date error on matched positive changes)
    type_correct = 0
    date_err_days_list: list[float] = []
    date_err_acq_list: list[int] = []
    per_change: list[dict[str, Any]] = []

    for chg in eval_pos:
        hits = matched_pos_by_id[chg["id"]]
        if hits:
            best_hit = max(hits, key=lambda h: float(h["confidence"]))
            rep_sid = str(best_hit["scene_after_id"])
            rep_idx = scene_index_by_id.get(rep_sid, -1)
            true_idx = int(chg["first_visible_acquisition"])
            true_sid = str(chg["first_visible_scene_id"])
            err_acq = abs(rep_idx - true_idx) if rep_idx >= 0 else None
            err_days = (
                abs((scene_dt_by_id[rep_sid] - scene_dt_by_id[true_sid]).total_seconds()) / 86400.0
                if (rep_sid in scene_dt_by_id and true_sid in scene_dt_by_id)
                else None
            )
            is_type_ok = best_hit["change_type"] == chg["type"]
            if is_type_ok:
                type_correct += 1
            if err_days is not None:
                date_err_days_list.append(err_days)
            if err_acq is not None:
                date_err_acq_list.append(err_acq)
            per_change.append(
                {
                    "id": chg["id"],
                    "split": chg["split"],
                    "true_type": chg["type"],
                    "pred_type": best_hit["change_type"],
                    "type_match": is_type_ok,
                    "matched": True,
                    "true_first_visible_scene": true_sid,
                    "reported_scene": rep_sid,
                    "date_error_acquisitions": err_acq,
                    "date_error_days": round(err_days, 2) if err_days is not None else None,
                    "confidence": best_hit["confidence"],
                }
            )
        else:
            per_change.append(
                {
                    "id": chg["id"],
                    "split": chg["split"],
                    "true_type": chg["type"],
                    "pred_type": None,
                    "type_match": False,
                    "matched": False,
                    "true_first_visible_scene": chg["first_visible_scene_id"],
                    "reported_scene": None,
                    "date_error_acquisitions": None,
                    "date_error_days": None,
                    "confidence": None,
                }
            )

    # Check how many distinct negative/confounder cases leaked through
    leaked_ids: set[str] = set()
    for neg_c in eval_neg_changes:
        for fa in false_alarm_cands:
            if fa.get("bbox") and _bbox_intersection_area(fa["bbox"], neg_c["geo_bbox"]) > 0.0:
                leaked_ids.add(neg_c["id"])

    for nc in eval_no_change:
        # 1) Unexplained false alarm overlapping this confounder's geo_bbox
        for fa in false_alarm_cands:
            if fa.get("bbox") and _bbox_intersection_area(fa["bbox"], nc["geo_bbox"]) > 0.0:
                leaked_ids.add(nc["id"])
        # 2) Cloud occlusion leak: reported candidate inside this cloud-covered scene fired ON the clouded scene
        if nc["confounder_type"] == "cloud_and_shadow":
            cloud_sids = set(nc.get("scene_ids", []))
            for cand in reported:
                if (
                    cand.get("bbox")
                    and _bbox_intersection_area(cand["bbox"], nc["geo_bbox"]) > 0.0
                    and str(cand.get("scene_after_id")) in cloud_sids
                ):
                    leaked_ids.add(nc["id"])

    type_accuracy = (type_correct / tp) if tp > 0 else 0.0
    mean_date_err_days = (
        round(sum(date_err_days_list) / len(date_err_days_list), 2)
        if date_err_days_list
        else None
    )
    mean_date_err_acq = (
        round(sum(date_err_acq_list) / len(date_err_acq_list), 2)
        if date_err_acq_list
        else None
    )

    return {
        "scope": split_filter or "all",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_positive_cases": total_pos,
        "total_negative_cases": total_neg_cases,
        "excluded_non_test_true_candidates": excluded_other_split_tp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alarm_rate": round(false_discovery_rate, 4),
        "false_positive_rate_neg": round(false_alarm_rate_neg, 4),
        "type_correct": type_correct,
        "type_accuracy": round(type_accuracy, 4),
        "mean_date_error_days": mean_date_err_days,
        "mean_date_error_acquisitions": mean_date_err_acq,
        "confounders_leaked": len(leaked_ids),
        "leaked_confounder_ids": sorted(leaked_ids),
        "per_change": per_change,
    }


def evaluate_change_and_ablation(
    *,
    db_path: Path,
    embedder: EmbedderProtocol,
    gt_dir: Path,
    threshold_path: Path,
) -> dict[str, Any]:
    """Run TEST-split change evaluation and 6-way ablation on ALL data and TEST split."""
    changes_gt = json.loads((gt_dir / "changes.json").read_text(encoding="utf-8"))["cases"]
    no_change_gt = json.loads((gt_dir / "no_change_cases.json").read_text(encoding="utf-8"))["cases"]
    threshold_meta = json.loads(threshold_path.read_text(encoding="utf-8"))
    base_cfg = ChangeAnalysisConfig.from_threshold_file(threshold_path)

    # Measure real first-run vs cached change analysis latency on an isolated DB copy
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        db_copy = tp / "terralens.db"
        shutil.copy2(db_path, db_copy)
        media_copy = tp / "change_media"
        clear_analyze_cache()
        cold_res = run_change_analysis(
            db_path=db_copy,
            media_dir=media_copy,
            embedder=embedder,
            config=base_cfg,
            persist=True,
        )
        warm_res = run_change_analysis(
            db_path=db_copy,
            media_dir=media_copy,
            embedder=embedder,
            config=base_cfg,
            persist=True,
        )
        clear_analyze_cache()
    gc.collect()

    conn = get_connection(db_path)
    try:
        scene_rows = conn.execute(
            "SELECT id, sensor, captured_at, file_path FROM scenes ORDER BY captured_at ASC"
        ).fetchall()
    finally:
        conn.close()
    scene_index_by_id = {str(r["id"]): idx for idx, r in enumerate(scene_rows)}
    scene_dt_by_id = {
        str(r["id"]): datetime.fromisoformat(str(r["captured_at"]).replace("Z", "+00:00"))
        for r in scene_rows
    }
    scene_loaders = [
        (
            lambda r=row: read_scene(
                Path(r["file_path"]),
                manifest_entry={
                    "id": r["id"],
                    "sensor": r["sensor"],
                    "datetime": r["captured_at"],
                },
            )
        )
        for row in scene_rows
    ]

    ablation_specs = [
        ("baseline", "All steps ON", base_cfg),
        (
            "no_registration",
            "Without co-registration",
            ChangeAnalysisConfig.from_threshold_file(threshold_path, enable_registration=False),
        ),
        (
            "no_normalization",
            "Without normalisation",
            ChangeAnalysisConfig.from_threshold_file(threshold_path, enable_normalization=False),
        ),
        (
            "no_quality_masks",
            "Without quality masks",
            ChangeAnalysisConfig.from_threshold_file(threshold_path, enable_quality_masks=False),
        ),
        (
            "no_seasonal_suppression",
            "Without seasonal suppression",
            ChangeAnalysisConfig.from_threshold_file(
                threshold_path, enable_seasonal_suppression=False
            ),
        ),
        (
            "no_persistence",
            "Without persistence",
            ChangeAnalysisConfig.from_threshold_file(threshold_path, enable_persistence=False),
        ),
    ]

    # Run configs sharing baseline preprocessing (True, True, True) first so baseline_pp can
    # be freed before running single-toggle preprocessing ablations, while preserving output order.
    indexed_specs = list(enumerate(ablation_specs))
    ordered_exec = sorted(
        indexed_specs,
        key=lambda item: not (
            item[1][2].enable_registration
            and item[1][2].enable_normalization
            and item[1][2].enable_quality_masks
        ),
    )

    baseline_pp: Any = None
    ablation_rows_by_idx: dict[int, dict[str, Any]] = {}
    baseline_test_eval: dict[str, Any] = {}
    baseline_all_eval: dict[str, Any] = {}

    for orig_idx, (key, label, cfg) in ordered_exec:
        is_baseline_pp = (
            cfg.enable_registration
            and cfg.enable_normalization
            and cfg.enable_quality_masks
        )
        t0 = time.perf_counter()
        if is_baseline_pp:
            if baseline_pp is None:
                baseline_pp = preprocess_scenes(scene_loaders, cfg)
            pp = baseline_pp
        else:
            if baseline_pp is not None:
                del baseline_pp
                baseline_pp = None
                gc.collect()
            pp = preprocess_scenes(scene_loaders, cfg)
        raw_cands = analyze_timeseries(pp, embedder, cfg)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cands = [format_candidate_summary(c) for c in raw_cands]
        if not is_baseline_pp:
            del pp
            gc.collect()

        test_eval = _evaluate_region_level(
            candidates=cands,
            changes_gt=changes_gt,
            no_change_gt=no_change_gt,
            scene_index_by_id=scene_index_by_id,
            scene_dt_by_id=scene_dt_by_id,
            split_filter="test",
        )
        all_eval = _evaluate_region_level(
            candidates=cands,
            changes_gt=changes_gt,
            no_change_gt=no_change_gt,
            scene_index_by_id=scene_index_by_id,
            scene_dt_by_id=scene_dt_by_id,
            split_filter=None,
        )
        if key == "baseline":
            baseline_test_eval = test_eval
            baseline_all_eval = all_eval

        ablation_rows_by_idx[orig_idx] = {
            "key": key,
            "label": label,
            "runtime_ms": elapsed_ms,
            "reported_count": sum(1 for c in cands if c["status"] != "suppressed"),
            "suppressed_count": sum(1 for c in cands if c["status"] == "suppressed"),
            "test": test_eval,
            "all_data": all_eval,
        }

    ablation_rows = [ablation_rows_by_idx[i] for i in range(len(ablation_specs))]

    del baseline_pp, scene_loaders
    gc.collect()

    return {
        "threshold_used": base_cfg.confidence_threshold,
        "val_calibration_summary": threshold_meta.get("val_summary", {}),
        "test_split": baseline_test_eval,
        "all_data_summary": baseline_all_eval,
        "latency_ms": {
            "first_run": cold_res["latency_ms"],
            "cached_run": warm_res["latency_ms"],
        },
        "ablation": ablation_rows,
    }


def evaluate_system_and_latencies(
    *,
    db_path: Path,
    index_dir: Path,
    embedder: EmbedderProtocol,
    reports_dir: Path,
    change_latencies: dict[str, float],
) -> dict[str, Any]:
    """Measure 50+ text and image query latencies and collect system/archive specs."""
    build_stats_path = reports_dir / "build_stats.json"
    build_stats = (
        json.loads(build_stats_path.read_text(encoding="utf-8"))
        if build_stats_path.is_file()
        else {}
    )

    conn = get_connection(db_path)
    try:
        scenes = conn.execute(
            "SELECT id, width_px, height_px, bounds_json FROM scenes ORDER BY captured_at ASC"
        ).fetchall()
        tile_ids = [
            str(r["id"])
            for r in conn.execute("SELECT id FROM tiles ORDER BY id ASC").fetchall()
        ]
    finally:
        conn.close()

    # Compute area from scene bounds (6 m/pixel)
    pixel_size_m = 6.0
    if scenes:
        w_px = int(scenes[0]["width_px"] or 1024)
        h_px = int(scenes[0]["height_px"] or 1024)
        footprint_km2 = round((w_px * pixel_size_m * h_px * pixel_size_m) / 1_000_000.0, 4)
        multi_temporal_km2 = round(footprint_km2 * len(scenes), 4)
    else:
        footprint_km2 = 0.0
        multi_temporal_km2 = 0.0

    # Measure >= 50 text queries
    text_pool = [
        "newly built structures near a river",
        "large vehicle concentrations on open ground",
        "water bodies",
        "dense forest",
        "road network",
        "farmland",
        "river expansion and lakes",
        "bare soil and cleared forest",
    ]
    text_latencies: list[float] = []
    for i in range(54):
        q = text_pool[i % len(text_pool)]
        t0 = time.perf_counter()
        search_by_text(
            TextSearchRequest(query=q, top_k=10),
            db_path=db_path,
            index_dir=index_dir,
            embedder=embedder,
        )
        text_latencies.append((time.perf_counter() - t0) * 1000.0)

    # Measure >= 50 image queries (by existing tile IDs)
    image_latencies: list[float] = []
    if tile_ids:
        step = max(1, len(tile_ids) // 54)
        sample_ids = [tile_ids[(i * step) % len(tile_ids)] for i in range(54)]
        for tid in sample_ids:
            t0 = time.perf_counter()
            search_by_tile_id(
                tid,
                top_k=10,
                filters=None,
                exclude_self=True,
                db_path=db_path,
                index_dir=index_dir,
                embedder=embedder,
            )
            image_latencies.append((time.perf_counter() - t0) * 1000.0)

    ram_total_gb = (
        round(psutil.virtual_memory().total / (1024 ** 3), 2)
        if psutil is not None
        else None
    )
    cpu_cores_logical = psutil.cpu_count(logical=True) if psutil is not None else None
    cpu_cores_physical = psutil.cpu_count(logical=False) if psutil is not None else None

    return {
        "dataset_label": "Synthetic demo archive",
        "indexed_footprint_km2": footprint_km2,
        "multi_temporal_extent_km2": multi_temporal_km2,
        "pixel_size_m": pixel_size_m,
        "scene_count": int(build_stats.get("scene_count", len(scenes))),
        "tile_count": int(build_stats.get("tile_count", len(tile_ids))),
        "build_time_seconds": build_stats.get("build_time_seconds"),
        "storage_bytes": build_stats.get("storage_bytes", {}),
        "index_backend": build_stats.get("index", {}).get("backend"),
        "latency_ms": {
            "text_query_count": len(text_latencies),
            "text_p50": round(float(np.percentile(text_latencies, 50)), 2) if text_latencies else 0.0,
            "text_p95": round(float(np.percentile(text_latencies, 95)), 2) if text_latencies else 0.0,
            "image_query_count": len(image_latencies),
            "image_p50": round(float(np.percentile(image_latencies, 50)), 2) if image_latencies else 0.0,
            "image_p95": round(float(np.percentile(image_latencies, 95)), 2) if image_latencies else 0.0,
            "change_first_run": change_latencies["first_run"],
            "change_cached_run": change_latencies["cached_run"],
        },
        "hardware": {
            "cpu_model": platform.processor() or platform.machine() or "unknown",
            "architecture": platform.machine(),
            "logical_cores": cpu_cores_logical,
            "physical_cores": cpu_cores_physical,
            "ram_total_gb": ram_total_gb,
            "os": platform.platform(),
            "python_version": platform.python_version(),
        },
    }


def _honesty_notes(report: dict[str, Any]) -> list[str]:
    val_summary = report["change_detection"].get("val_calibration_summary", {})
    val_prec = val_summary.get("precision", "n/a")
    thr = report["change_detection"]["threshold_used"]
    emb_tier = report["retrieval"]["embedder_tier"]
    test_pos = report["change_detection"]["test_split"]["total_positive_cases"]
    test_neg = report["change_detection"]["test_split"]["total_negative_cases"]
    return [
        "All imagery and ground truth come from the Synthetic demo archive generated for TerraLens.",
        "Detector heuristics and rules were developed alongside this synthetic archive, so test-split scores are indicative rather than an independent benchmark.",
        f"The test split is small ({test_pos} persistent change cases, 1 late change, and {test_neg - 1} no-change confounder cases), so one outcome shifts percentages markedly.",
        f"Confidence threshold ({thr}) was selected strictly on the VAL split; cell-level VAL precision was {val_prec} (short of the 0.90 target due to nc_002 overlapping real changes), so the VAL fallback floor was retained.",
        f"Embeddings ran on the deterministic fallback tier ({emb_tier}), not downloaded RemoteCLIP/GeoRSCLIP weights.",
        "No real satellite imagery was evaluated; every metric above measures only the offline synthetic archive.",
    ]


def render_markdown(report: dict[str, Any]) -> str:
    ret = report["retrieval"]
    chg = report["change_detection"]
    test_m = chg["test_split"]
    sys_m = report["system"]
    lat = sys_m["latency_ms"]
    hw = sys_m["hardware"]
    storage = sys_m.get("storage_bytes", {})

    lines = [
        "# TerraLens Offline Evaluation Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Dataset:** {report['dataset_label']}",
        f"- **Embedder Tier:** `{ret['embedder_tier']}` (`{ret['embedder_model']}`, {ret['embedding_dim']}d)",
        f"- **VAL Confidence Threshold:** `{chg['threshold_used']}`",
        "",
        "## 1. Semantic Retrieval Metrics (`retrieval_relevance.json`)",
        "",
        "| Query | Hits@1 | Recall@1 | Hits@5 | Recall@5 | Hits@10 | Recall@10 | nDCG@10 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for q in ret["per_query"]:
        tr = q["total_relevant"]
        lines.append(
            f"| {q['query']} | {q['hits_at_1']}/{tr} | {q['recall_at_1']:.4f} | "
            f"{q['hits_at_5']}/{tr} | {q['recall_at_5']:.4f} | "
            f"{q['hits_at_10']}/{tr} | {q['recall_at_10']:.4f} | {q['ndcg_at_10']:.4f} |"
        )
    avg = ret["macro_avg"]
    lines.extend(
        [
            f"| **Macro Average (6 queries)** | — | **{avg['recall_at_1']:.4f}** | — | **{avg['recall_at_5']:.4f}** | — | **{avg['recall_at_10']:.4f}** | **{avg['ndcg_at_10']:.4f}** |",
            "",
            "## 2. Change Detection — Region Level (`TEST` split only)",
            "",
            f"- **Precision:** {test_m['precision']:.4f} ({test_m['tp']} of {test_m['tp'] + test_m['fp']})",
            f"- **Recall:** {test_m['recall']:.4f} ({test_m['tp']} of {test_m['total_positive_cases']})",
            f"- **F1:** {test_m['f1']:.4f}",
            f"- **False-Alarm Rate (FDR):** {test_m['false_alarm_rate']:.4f} ({test_m['fp']} false alarms across {test_m['total_negative_cases']} negative test cases)",
            f"- **Type Accuracy (matched):** {test_m['type_accuracy']:.4f} ({test_m['type_correct']} of {test_m['tp']})",
            f"- **Mean Date Error:** {test_m['mean_date_error_days']} days ({test_m['mean_date_error_acquisitions']} acquisitions)",
            "",
            "## 3. Ablation Study (`TEST` split and `ALL` data)",
            "",
            "| Config | Scope | Precision | Recall | False Alarms | Confounders Leaked |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for row in chg["ablation"]:
        tm = row["test"]
        am = row["all_data"]
        lines.append(
            f"| {row['label']} | **TEST split** | {tm['precision']:.4f} ({tm['tp']}/{tm['tp'] + tm['fp']}) | "
            f"{tm['recall']:.4f} ({tm['tp']}/{tm['total_positive_cases']}) | {tm['fp']} | {tm['confounders_leaked']}/{tm['total_negative_cases']} |"
        )
        lines.append(
            f"| {row['label']} | **ALL data** | {am['precision']:.4f} ({am['tp']}/{am['tp'] + am['fp']}) | "
            f"{am['recall']:.4f} ({am['tp']}/{am['total_positive_cases']}) | {am['fp']} | {am['confounders_leaked']}/{am['total_negative_cases']} |"
        )

    lines.extend(
        [
            "",
            "## 4. System & Latency Benchmarks",
            "",
            f"- **Indexed Footprint:** {sys_m['indexed_footprint_km2']} km² ({sys_m['multi_temporal_extent_km2']} km² across {sys_m['scene_count']} acquisitions, {sys_m['pixel_size_m']} m/px)",
            f"- **Archive:** {sys_m['scene_count']} scenes, {sys_m['tile_count']} tiles, build time {sys_m['build_time_seconds']} s",
            f"- **Storage:** DB {storage.get('sqlite_db_bytes')} B, Thumbnails {storage.get('thumbnails_bytes')} B, Index {storage.get('index_bytes')} B, Total {storage.get('total_archive_and_artifacts_bytes')} B",
            f"- **Text Queries (n={lat['text_query_count']}):** p50 = {lat['text_p50']} ms, p95 = {lat['text_p95']} ms",
            f"- **Image Queries (n={lat['image_query_count']}):** p50 = {lat['image_p50']} ms, p95 = {lat['image_p95']} ms",
            f"- **Change Analysis:** First run = {lat['change_first_run']} ms, Cached = {lat['change_cached_run']} ms",
            f"- **Hardware:** {hw['cpu_model']} ({hw['physical_cores']}P/{hw['logical_cores']}L cores), {hw['ram_total_gb']} GB RAM, {hw['os']}, Python {hw['python_version']}",
            "",
            "## 5. Honesty Notes",
            "",
        ]
    )
    for note in report["honesty_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    db_path: Path | None = None,
    index_dir: Path | None = None,
    models_dir: Path | None = None,
    gt_dir: Path | None = None,
    threshold_path: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_db = db_path or get_db_path()
    resolved_index = index_dir or INDEX_DIR
    resolved_models = models_dir or MODELS_DIR
    resolved_gt = gt_dir or (DATA_DIR / "ground_truth")
    resolved_thr = threshold_path or CHANGE_THRESHOLD_PATH
    resolved_reports = reports_dir or REPORTS_DIR
    resolved_reports.mkdir(parents=True, exist_ok=True)

    embedder = select_embedder(resolved_models)
    retrieval_res = evaluate_retrieval(
        db_path=resolved_db,
        index_dir=resolved_index,
        embedder=embedder,
        gt_dir=resolved_gt,
    )
    change_res = evaluate_change_and_ablation(
        db_path=resolved_db,
        embedder=embedder,
        gt_dir=resolved_gt,
        threshold_path=resolved_thr,
    )
    system_res = evaluate_system_and_latencies(
        db_path=resolved_db,
        index_dir=resolved_index,
        embedder=embedder,
        reports_dir=resolved_reports,
        change_latencies=change_res["latency_ms"],
    )

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_label": "Synthetic demo archive",
        "retrieval": retrieval_res,
        "change_detection": change_res,
        "system": system_res,
    }
    report["honesty_notes"] = _honesty_notes(report)

    json_path = resolved_reports / "evaluation.json"
    md_path = resolved_reports / "evaluation.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    report = run_evaluation()
    test_m = report["change_detection"]["test_split"]
    avg = report["retrieval"]["macro_avg"]
    lat = report["system"]["latency_ms"]
    print(f"Saved reports/evaluation.json and reports/evaluation.md")
    print(f"Retrieval macro avg: Recall@5={avg['recall_at_5']}, Recall@10={avg['recall_at_10']}, nDCG@10={avg['ndcg_at_10']}")
    print(f"Change TEST split: TP={test_m['tp']}/{test_m['total_positive_cases']}, FP={test_m['fp']}, P={test_m['precision']}, R={test_m['recall']}, F1={test_m['f1']}")
    print(f"Latency ms: text p50={lat['text_p50']} p95={lat['text_p95']} | image p50={lat['image_p50']} p95={lat['image_p95']} | change first={lat['change_first_run']} cached={lat['change_cached_run']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
