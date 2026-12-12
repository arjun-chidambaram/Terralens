export type AuditDecision = 'confirm' | 'reject' | 'undo'

export type ExportFormat = 'geojson' | 'csv'

export interface AuditLogEntry {
  id: number
  created_at: string
  event_type: string
  actor: string
  entity_type: string | null
  entity_id: string | null
  decision: string | null
  note: string | null
  previous_status: string | null
  new_status: string | null
  payload: Record<string, unknown>
  prev_hash: string | null
  entry_hash: string | null
}

export interface AuditLogsResponse {
  count: number
  dataset_label: string
  entries: AuditLogEntry[]
}

export interface AuditLogsFilters {
  decision?: string
  candidate_id?: string
  event_type?: string
  date_from?: string
  date_to?: string
  limit?: number
}

export interface ProvenanceSceneItem {
  scene_id: string
  sensor: string | null
  captured_at: string
  sha256: string
}

export interface ProvenanceEmbedderInfo {
  tier: string
  model_name: string
  dim: number
  checkpoint?: string | null
  fallback_active?: boolean
}

export interface ProvenanceVectorIndexInfo {
  backend?: string
  ntotal?: number
  embedding_dim?: number
  [key: string]: unknown
}

export interface ProvenanceThresholdInfo {
  confidence_threshold: number
  target_precision?: number | null
  split_used?: string | null
  calibrated_at?: string | null
}

export interface AuditProvenanceResponse {
  dataset_label: string
  is_synthetic: boolean
  scene_count: number
  tile_count: number
  audit_entry_count: number
  candidate_status_counts: Record<string, number>
  scenes: ProvenanceSceneItem[]
  embedder: ProvenanceEmbedderInfo
  vector_index: ProvenanceVectorIndexInfo
  change_config: Record<string, unknown>
  change_threshold: ProvenanceThresholdInfo
  config_hash: string
  models_dir?: string
  library_versions: Record<string, string>
}

export interface ExportDownloadResult {
  filename: string
  bytes: number
}
