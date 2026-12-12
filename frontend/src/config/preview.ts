export const IS_PREVIEW_MODE = import.meta.env.VITE_PREVIEW === '1'

export const PREVIEW_BANNER_TEXT =
  "Online preview. Snapshot of results computed offline on a Synthetic demo archive. The real TerraLens runs fully offline on the analyst's own machine."

export const PRECOMPUTED_PREVIEW_QUERIES = [
  'newly built structures near a river',
  'large vehicle concentrations on open ground',
  'water bodies',
  'dense forest',
  'road network',
  'farmland',
] as const

const previewJsonCache = new Map<string, Promise<unknown>>()

export async function fetchPreviewJson<T>(
  relPath: string,
  signal?: AbortSignal,
): Promise<T> {
  const normalized = relPath.replace(/^\/+/, '')
  let pending = previewJsonCache.get(normalized)
  if (!pending) {
    pending = fetch(`/preview-data/${normalized}`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    }).then(async (res) => {
      if (!res.ok) {
        previewJsonCache.delete(normalized)
        throw new Error(`Preview snapshot missing: ${normalized} (${res.status})`)
      }
      return res.json()
    })
    previewJsonCache.set(normalized, pending)
  }
  return (await pending) as T
}
