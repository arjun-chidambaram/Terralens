import { fetchPreviewJson } from '../config/preview'
import type {
  ChangeAnalyzeResponse,
  ChangeCandidate,
  ChangeJobStatusResponse,
  ChangeScenesResponse,
} from '../types/change'

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: unknown }
    if (typeof data?.detail === 'string') return data.detail
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      const first = data.detail[0] as { msg?: string }
      if (first?.msg) return first.msg
    }
  } catch {
    // Fallback to HTTP status
  }
  return `Request failed with status ${response.status}`
}

export async function fetchChangeScenes(
  signal?: AbortSignal,
): Promise<ChangeScenesResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    return fetchPreviewJson<ChangeScenesResponse>('change_scenes.json', signal)
  }

  const response = await fetch('/change/scenes', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ChangeScenesResponse
}

export interface AnalyzeParams {
  bbox: [number, number, number, number] | null
  date_from: string | null
  date_to: string | null
}

export async function startChangeAnalysisJob(
  params: AnalyzeParams,
  signal?: AbortSignal,
): Promise<ChangeJobStatusResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    void params
    void signal
    throw new Error(
      'Run analysis is disabled in the read-only online preview. Showing the saved offline snapshot result.',
    )
  }

  const response = await fetch('/change/analyze?async=true', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      bbox: params.bbox,
      date_from: params.date_from || null,
      date_to: params.date_to || null,
    }),
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ChangeJobStatusResponse
}

export async function fetchChangeJobStatus(
  jobId: string,
  signal?: AbortSignal,
): Promise<ChangeJobStatusResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    const snap = await fetchChangeCandidates(true, signal)
    return {
      job_id: jobId,
      status: 'completed',
      stage: 'completed',
      stage_label: 'Loaded static offline snapshot',
      percent: 100,
      cached: true,
      result: {
        analyzed_scenes: 8,
        cached: true,
        latency_ms: 0,
        config: {},
        reported_count: snap.reported_count,
        suppressed_count: snap.suppressed_count,
        candidates: snap.candidates,
      },
    }
  }

  const response = await fetch(`/change/jobs/${encodeURIComponent(jobId)}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ChangeJobStatusResponse
}

export async function fetchChangeCandidates(
  includeSuppressed = true,
  signal?: AbortSignal,
): Promise<{
  count: number
  reported_count: number
  suppressed_count: number
  candidates: ChangeCandidate[]
}> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    const snap = await fetchPreviewJson<{
      count: number
      reported_count: number
      suppressed_count: number
      candidates: ChangeCandidate[]
    }>('change_candidates.json', signal)
    if (includeSuppressed) return snap
    const reported = snap.candidates.filter((c) => c.status !== 'suppressed')
    return {
      count: reported.length,
      reported_count: reported.length,
      suppressed_count: snap.suppressed_count,
      candidates: reported,
    }
  }

  const response = await fetch(
    `/change/candidates?include_suppressed=${includeSuppressed ? 'true' : 'false'}`,
    {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    },
  )
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as {
    count: number
    reported_count: number
    suppressed_count: number
    candidates: ChangeCandidate[]
  }
}

export async function fetchChangeCandidateDetail(
  candidateId: string,
  signal?: AbortSignal,
): Promise<ChangeCandidate> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    const snap = await fetchChangeCandidates(true, signal)
    const found = snap.candidates.find((c) => c.id === candidateId)
    if (!found) {
      throw new Error(`Candidate "${candidateId}" not found in preview snapshot`)
    }
    return found
  }

  const response = await fetch(
    `/change/candidates/${encodeURIComponent(candidateId)}`,
    {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    },
  )
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ChangeCandidate
}

export type { ChangeAnalyzeResponse }
