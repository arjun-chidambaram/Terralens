export interface ChangeSceneItem {
  scene_id: string
  date: string
  sensor: string | null
  cloud_fraction: number
  tile_count: number
  bounds: [number, number, number, number] | null
  is_synthetic: boolean
  source_label: string
}

export interface ChangeScenesResponse {
  count: number
  scenes: ChangeSceneItem[]
}

export interface ChangeExplanation {
  signals_used?: string[]
  confounders_suppressed?: string[]
  processing_steps?: string[]
  last_clear_before_date?: string
  first_visible_date?: string
  supporting_later_observations?: number
  blob_area_px?: number
  residual_shift_px?: number
  suppression_reason?: string | null
  matching_suppression_reasons?: string[]
}

export interface ChangeCandidate {
  id: string
  cell_id: string
  scene_before_id: string
  scene_after_id: string
  before_date: string
  after_date: string
  change_type: string
  change_score: number
  confidence: number
  status: 'pending' | 'approved' | 'rejected' | 'needs_review' | 'suppressed'
  suppression_reason: string | null
  residual_shift_px: number | null
  bbox: [number, number, number, number] | null
  pixel_bbox: [number, number, number, number] | null
  before_image_url: string
  after_image_url: string
  mask_overlay_url: string
  explanation: ChangeExplanation
}

export interface ChangeAnalyzeResponse {
  analyzed_scenes: number
  reported_count: number
  suppressed_count: number
  cached?: boolean
  latency_ms: number
  config: Record<string, unknown>
  candidates: ChangeCandidate[]
}

export interface ChangeJobStatusResponse {
  job_id: string
  status: 'running' | 'completed' | 'failed'
  percent: number
  stage: string
  stage_label: string
  cached?: boolean
  error?: string | null
  result?: ChangeAnalyzeResponse | null
}
