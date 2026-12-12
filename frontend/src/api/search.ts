import { fetchPreviewJson } from '../config/preview'
import type {
  ArchiveExtentResponse,
  SearchFilters,
  SearchResponse,
  SearchResultTile,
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

function applyPreviewSearchFilters(
  rows: SearchResultTile[],
  filters: SearchFilters,
  topK: number,
): SearchResultTile[] {
  const filtered = rows.filter((tile) => {
    if (filters.sensor && tile.sensor.toLowerCase() !== filters.sensor.toLowerCase()) {
      return false
    }
    if (
      filters.max_cloud_fraction !== undefined &&
      filters.max_cloud_fraction !== null &&
      tile.cloud_fraction > filters.max_cloud_fraction
    ) {
      return false
    }
    const day = tile.acquisition_date.slice(0, 10)
    if (filters.date_from && day < filters.date_from) return false
    if (filters.date_to && day > filters.date_to) return false
    if (filters.bbox && filters.bbox.length === 4) {
      const [bx0, by0, bx1, by1] = filters.bbox
      const [tx0, ty0, tx1, ty1] = tile.bounds
      if (tx1 <= bx0 || tx0 >= bx1 || ty1 <= by0 || ty0 >= by1) {
        return false
      }
    }
    return true
  })
  return filtered.slice(0, topK)
}

export async function fetchArchiveExtent(
  signal?: AbortSignal,
): Promise<ArchiveExtentResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    return fetchPreviewJson<ArchiveExtentResponse>('search_extent.json', signal)
  }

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
  if (import.meta.env.VITE_PREVIEW === '1') {
    const map = await fetchPreviewJson<Record<string, SearchResponse>>(
      'search_queries.json',
      signal,
    )
    const key = query.trim().toLowerCase()
    const match = map[key]
    if (!match) {
      throw new Error(
        'Online preview supports only the 6 precomputed queries shown as chips below. Run TerraLens locally for arbitrary free-text search.',
      )
    }
    const filtered = applyPreviewSearchFilters(match.results, filters, topK)
    return {
      ...match,
      results: filtered,
      latency_ms: 0.4,
    }
  }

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
  if (import.meta.env.VITE_PREVIEW === '1') {
    const map = await fetchPreviewJson<Record<string, SearchResponse>>(
      'search_similar.json',
      signal,
    )
    const match = map[tileId]
    if (!match) {
      throw new Error(
        `Online preview stores "More like this" results only for tiles shown in the 6 precomputed queries ("${tileId}" was not precomputed).`,
      )
    }
    const filtered = applyPreviewSearchFilters(match.results, filters, topK)
    return {
      ...match,
      results: filtered,
      latency_ms: 0.4,
    }
  }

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
  if (import.meta.env.VITE_PREVIEW === '1') {
    throw new Error(
      'Image upload search is disabled in the read-only online preview. Run TerraLens locally to upload imagery.',
    )
  }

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
