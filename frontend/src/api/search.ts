import type {
  ArchiveExtentResponse,
  SearchFilters,
  SearchResponse,
} from '../types/search'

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

export async function fetchArchiveExtent(
  signal?: AbortSignal,
): Promise<ArchiveExtentResponse> {
  const response = await fetch('/search/extent', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as ArchiveExtentResponse
}

export async function searchByText(
  query: string,
  filters: SearchFilters,
  topK = 12,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const response = await fetch('/search/text', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      query,
      top_k: topK,
      filters: cleanFilters(filters),
    }),
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as SearchResponse
}

export async function searchSimilarTile(
  tileId: string,
  filters: SearchFilters,
  topK = 12,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const response = await fetch('/search/image', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      tile_id: tileId,
      top_k: topK,
      exclude_self: true,
      filters: cleanFilters(filters),
    }),
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as SearchResponse
}

export async function searchByImageFile(
  file: File,
  filters: SearchFilters,
  topK = 12,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const form = new FormData()
  form.append('file', file)
  form.append('top_k', String(topK))
  const cleaned = cleanFilters(filters)
  if (cleaned) {
    form.append('filters', JSON.stringify(cleaned))
  }
  const response = await fetch('/search/image', {
    method: 'POST',
    body: form,
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as SearchResponse
}

function cleanFilters(filters: SearchFilters): SearchFilters | null {
  const out: SearchFilters = {}
  if (filters.bbox && filters.bbox.length === 4) {
    out.bbox = filters.bbox
  }
  if (filters.date_from) out.date_from = filters.date_from
  if (filters.date_to) out.date_to = filters.date_to
  if (filters.sensor) out.sensor = filters.sensor
  if (
    filters.max_cloud_fraction !== undefined &&
    filters.max_cloud_fraction !== null &&
    filters.max_cloud_fraction < 1.0
  ) {
    out.max_cloud_fraction = filters.max_cloud_fraction
  }
  return Object.keys(out).length > 0 ? out : null
}
