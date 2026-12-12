import { fetchPreviewJson } from '../config/preview'
import type { SystemInfoResponse } from '../types/system'

export async function fetchSystemInfo(signal?: AbortSignal): Promise<SystemInfoResponse> {
  if (import.meta.env.VITE_PREVIEW === '1') {
    const snap = await fetchPreviewJson<SystemInfoResponse>('system_info.json', signal)
    return {
      ...snap,
      network_status: 'ONLINE',
      network_check: {
        status: 'ONLINE',
        checked_at: snap.network_check?.checked_at ?? new Date().toISOString(),
        target: 'static-snapshot',
        timeout_seconds: 0,
        latency_ms: null,
        detail: 'Static online preview snapshot — ingestion, live analysis, and review mutations are disabled.',
      },
    }
  }

  const response = await fetch('/system/info', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(`System info request failed (${response.status})`)
  }
  return (await response.json()) as SystemInfoResponse
}
