import type {
  DiscoveryClustersResponse,
  DiscoverySimilarResponse,
} from '../types/discovery'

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

export async function fetchDiscoveryClusters(
  params?: { scene_id?: string | null; sensor?: string | null },
  signal?: AbortSignal,
): Promise<DiscoveryClustersResponse> {
  const search = new URLSearchParams()
  if (params?.scene_id) search.set('scene_id', params.scene_id)
  if (params?.sensor) search.set('sensor', params.sensor)
  const qs = search.toString()
  const url = qs ? `/discovery/clusters?${qs}` : '/discovery/clusters'

  const response = await fetch(url, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as DiscoveryClustersResponse
}

export async function fetchSimilarSites(
  tileId: string,
  topK = 8,
  signal?: AbortSignal,
): Promise<DiscoverySimilarResponse> {
  const search = new URLSearchParams({
    tile_id: tileId,
    top_k: String(topK),
  })
  const response = await fetch(`/discovery/similar?${search.toString()}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as DiscoverySimilarResponse
}
