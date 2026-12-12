import type { ChangeCandidate } from './change'

export type ReviewDecisionType = 'confirm' | 'reject' | 'undo'

export interface ReviewQueueItem extends ChangeCandidate {
  base_confidence: number
  reranked_score: number
  feedback_delta: number
  base_rank: number
  rank: number
  notes?: string | null
  updated_at?: string | null
}

export interface ReviewedQueueItem extends ChangeCandidate {
  decision: 'confirm' | 'reject'
  notes?: string | null
  updated_at?: string | null
}

export interface ReviewQueueResponse {
  count: number
  dataset_label: string
  feedback_active: boolean
  feedback_method: string
  confirmed_count: number
  rejected_count: number
  items: ReviewQueueItem[]
  reviewed_items: ReviewedQueueItem[]
}

export interface ReviewDecisionRequest {
  decision: ReviewDecisionType
  note?: string
}

export interface ReviewAuditEntry {
  id: number
  created_at: string
  event_type: string
  actor: string
  entity_type: string | null
  entity_id: string | null
  payload: Record<string, unknown>
  prev_hash?: string | null
  entry_hash?: string | null
}

export interface ReviewDecisionResponse {
  candidate: ChangeCandidate & {
    notes?: string | null
    updated_at?: string | null
  }
  decision: ReviewDecisionType
  status: string
  audit_entry: ReviewAuditEntry
}
