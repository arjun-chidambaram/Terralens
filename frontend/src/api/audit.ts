import { fetchPreviewJson } from '../config/preview'
import type {
  AuditLogsFilters,
  AuditLogsResponse,
  AuditProvenanceResponse,
  ExportDownloadResult,
  ExportFormat,
} from '../types/audit'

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

export async function fetchAuditLogs(
  filters: AuditLogsFilters = {},
  signal?: AbortSignal,
): Promise<AuditLogsResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    const snap = await fetchPreviewJson<AuditLogsResponse>('audit_logs.json', signal)
    const filtered = snap.entries.filter((entry) => {
      if (filters.decision?.trim() && entry.decision !== filters.decision.trim()) {
        return false
      }
      if (
        filters.candidate_id?.trim() &&
        entry.entity_id !== filters.candidate_id.trim()
      ) {
        return false
      }
      if (
        filters.event_type?.trim() &&
        entry.event_type !== filters.event_type.trim()
      ) {
        return false
      }
      const day = entry.created_at.slice(0, 10)
      if (filters.date_from?.trim() && day < filters.date_from.trim()) {
        return false
      }
      if (filters.date_to?.trim() && day > filters.date_to.trim()) {
        return false
      }
      return true
    })
    const limit = filters.limit ?? 200
    const sliced = filtered.slice(0, limit)
    return {
      ...snap,
      count: sliced.length,
      entries: sliced,
    }
  }

  const params = new URLSearchParams()
  if (filters.decision?.trim()) {
    params.set('decision', filters.decision.trim())
  }
  if (filters.candidate_id?.trim()) {
    params.set('candidate_id', filters.candidate_id.trim())
  }
  if (filters.event_type?.trim()) {
    params.set('event_type', filters.event_type.trim())
  }
  if (filters.date_from?.trim()) {
    params.set('date_from', filters.date_from.trim())
  }
  if (filters.date_to?.trim()) {
    params.set('date_to', filters.date_to.trim())
  }
  params.set('limit', String(filters.limit ?? 200))

  const response = await fetch(`/audit/logs?${params.toString()}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as AuditLogsResponse
}

export async function fetchAuditProvenance(
  signal?: AbortSignal,
): Promise<AuditProvenanceResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    return fetchPreviewJson<AuditProvenanceResponse>('audit_provenance.json', signal)
  }

  const response = await fetch('/audit/provenance', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }
  return (await response.json()) as AuditProvenanceResponse
}

function parseDownloadFilename(
  contentDisposition: string | null,
  fallback: string,
): string {
  if (!contentDisposition) return fallback
  const match = /filename\*?=(?:UTF-8''|"?)([^";\n]+)"?/i.exec(
    contentDisposition,
  )
  if (!match?.[1]) return fallback
  const cleaned = match[1].trim().replace(/[/\\]/g, '')
  return cleaned || fallback
}

export async function downloadAuditExport(
  format: ExportFormat,
  signal?: AbortSignal,
): Promise<ExportDownloadResult> {
  const endpoint =
    import.meta.env.VITE_PREVIEW === '1'
      ? `/preview-data/exports/terralens_export.${format}`
      : `/export?format=${encodeURIComponent(format)}`

  const response = await fetch(endpoint, {
    method: 'GET',
    signal,
  })
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response))
  }

  const blob = await response.blob()
  const fallbackName =
    format === 'geojson'
      ? 'terralens_export.geojson'
      : 'terralens_export.csv'
  const filename = parseDownloadFilename(
    response.headers.get('Content-Disposition'),
    fallbackName,
  )

  const objectUrl = URL.createObjectURL(blob)
  try {
    const anchor = document.createElement('a')
    anchor.href = objectUrl
    anchor.download = filename
    anchor.style.display = 'none'
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000)
  }

  return { filename, bytes: blob.size }
}
