export interface RetrievalQueryMetric {
  query: string
  total_relevant: number
  hits_at_1: number
  hits_at_5: number
  hits_at_10: number
  recall_at_1: number
  recall_at_5: number
  recall_at_10: number
  hit_rate_at_1: number
  hit_rate_at_5: number
  hit_rate_at_10: number
  ndcg_at_10: number
  top_hit_cell: string | null
  top_hit_score: number | null
}

export interface RetrievalEvaluation {
  embedder_tier: string
  embedder_model: string
  embedding_dim: number
  query_count: number
  macro_avg: {
    recall_at_1: number
    recall_at_5: number
    recall_at_10: number
    hit_rate_at_1: number
    hit_rate_at_5: number
    hit_rate_at_10: number
    ndcg_at_10: number
  }
  per_query: RetrievalQueryMetric[]
}

export interface RegionMetrics {
  scope: string
  tp: number
  fp: number
  fn: number
  total_positive_cases: number
  total_negative_cases: number
  excluded_non_test_true_candidates: number
  precision: number
  recall: number
  f1: number
  false_alarm_rate: number
  false_positive_rate_neg: number
  type_correct: number
  type_accuracy: number
  mean_date_error_days: number | null
  mean_date_error_acquisitions: number | null
  confounders_leaked: number
  leaked_confounder_ids: string[]
}

export interface AblationRow {
  key: string
  label: string
  runtime_ms: number
  reported_count: number
  suppressed_count: number
  test: RegionMetrics
  all_data: RegionMetrics
}

export interface ChangeDetectionEvaluation {
  threshold_used: number
  val_calibration_summary: {
    precision?: number
    recall?: number
    f1?: number
    note?: string
  }
  test_split: RegionMetrics
  all_data_summary: RegionMetrics
  latency_ms: {
    first_run: number
    cached_run: number
  }
  ablation: AblationRow[]
}

export interface SystemEvaluation {
  dataset_label: string
  indexed_footprint_km2: number
  multi_temporal_extent_km2: number
  pixel_size_m: number
  scene_count: number
  tile_count: number
  build_time_seconds: number | null
  storage_bytes: Record<string, number>
  index_backend: string | null
  latency_ms: {
    text_query_count: number
    text_p50: number
    text_p95: number
    image_query_count: number
    image_p50: number
    image_p95: number
    change_first_run: number
    change_cached_run: number
  }
  hardware: {
    cpu_model: string
    architecture: string
    logical_cores: number | null
    physical_cores: number | null
    ram_total_gb: number | null
    os: string
    python_version: string
  }
}

export interface EvaluationReportResponse {
  schema_version: string
  generated_at: string
  dataset_label: string
  retrieval: RetrievalEvaluation
  change_detection: ChangeDetectionEvaluation
  system: SystemEvaluation
  honesty_notes: string[]
}
