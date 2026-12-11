import type { SystemInfoResponse } from '../types/system'

export async function fetchSystemInfo(signal?: AbortSignal): Promise<SystemInfoResponse> {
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
