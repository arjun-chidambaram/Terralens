import { fetchPreviewJson } from '../config/preview'
import type { EvaluationReportResponse } from '../types/evaluation'

export async function fetchEvaluationReport(
  signal?: AbortSignal,
): Promise<EvaluationReportResponse | null> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    try {
      return await fetchPreviewJson<EvaluationReportResponse>('evaluation.json', signal)
    } catch {
      return null
    }
  }

  const response = await fetch('/eval/report', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (response.status === 404) {
    return null
  }
  if (!response.ok) {
    let detail = `Failed to load evaluation report (${response.status})`
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body?.detail === 'string') {
        detail = body.detail
      }
    } catch {
      // Fallback
    }
    throw new Error(detail)
  }
  return (await response.json()) as EvaluationReportResponse
}
