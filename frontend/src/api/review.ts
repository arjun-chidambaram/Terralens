import type {
  ReviewDecisionRequest,
  ReviewDecisionResponse,
  ReviewQueueResponse,
} from '../types/review'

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

export async function fetchReviewQueue(
  signal?: AbortSignal,
): Promise<ReviewQueueResponse> {
  const response = await fetch('/review/queue', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ReviewQueueResponse
}

export async function submitReviewDecision(
  candidateId: string,
  payload: ReviewDecisionRequest,
  signal?: AbortSignal,
): Promise<ReviewDecisionResponse> {
  const body: ReviewDecisionRequest = {
    decision: payload.decision,
  }
  if (payload.note !== undefined && payload.note.trim().length > 0) {
    body.note = payload.note.trim()
  }

  const response = await fetch(`/review/${encodeURIComponent(candidateId)}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ReviewDecisionResponse
}
