import type { BadgeTone } from '../components'

export function formatShortDate(isoDate?: string | null): string {
  if (!isoDate) return '—'
  return isoDate.slice(0, 10)
}

export function formatCellName(cellId: string): string {
  const match = /^r(\d+)c(\d+)$/i.exec(cellId.trim())
  if (!match) return cellId
  const row = Number(match[1]) + 1
  const col = Number(match[2]) + 1
  return `Sector Row ${row}, Col ${col}`
}

export function formatChangeType(rawType?: string | null): string {
  const map: Record<string, string> = {
    construction: 'Construction',
    clearance: 'Forest clearance',
    water_extent_variation: 'Water extent variation',
    road_development: 'Road development',
    seasonal_vegetation: 'Seasonal vegetation',
    cloud_and_shadow: 'Cloud & shadow',
    snow_like_bright_patch: 'Snow-like patch',
    haze: 'Haze',
    registration_shift: 'Registration shift',
    sensor_difference: 'Sensor difference',
    other: 'Other change',
    no_change: 'No structural change',
  }
  if (!rawType) return 'Unclassified'
  return map[rawType] ?? 'Other change'
}

export function changeTypeTone(rawType?: string | null): BadgeTone {
  switch (rawType) {
    case 'construction':
    case 'water_extent_variation':
      return 'teal'
    case 'clearance':
    case 'road_development':
      return 'amber'
    case 'cloud_and_shadow':
    case 'snow_like_bright_patch':
    case 'haze':
    case 'registration_shift':
    case 'sensor_difference':
    case 'seasonal_vegetation':
      return 'neutral'
    default:
      return 'neutral'
  }
}

export function formatSuppressionReason(reason?: string | null): string {
  const map: Record<string, string> = {
    'cloud/shadow': 'Cloud or shadow',
    cloud: 'Cloud or shadow',
    haze: 'Haze',
    snow_like_bright_patch: 'Snow-like patch',
    registration: 'Registration shift',
    sensor: 'Sensor difference',
    seasonal: 'Seasonal change',
    insufficient_persistence: 'Not enough later observations',
    below_threshold: 'Below confidence threshold',
  }
  if (!reason) return 'Suppressed confounder'
  return map[reason] ?? 'Suppressed confounder'
}

export function formatJobStage(stage?: string | null): string {
  const map: Record<string, string> = {
    queued: 'Queued',
    loading: 'Loading scenes',
    co_registration: 'Co-registration',
    normalisation: 'Normalisation',
    masks: 'Quality masks',
    evidence: 'Change evidence',
    persistence: 'Temporal persistence',
    rendering: 'Rendering overlays',
    cached: 'Cached result',
    completed: 'Completed',
    failed: 'Failed',
  }
  if (!stage) return 'Processing'
  return map[stage] ?? 'Processing'
}

export function formatSignalPlainLanguage(raw: string): string {
  const ndviMatch = /^ndvi_delta\s*\(([^)]+)\)$/i.exec(raw.trim())
  if (ndviMatch) {
    const num = Number(ndviMatch[1])
    if (!Number.isNaN(num)) {
      return num < 0
        ? `Vegetation greenness index decreased by ${Math.abs(num).toFixed(3)}`
        : `Vegetation greenness index increased by ${num.toFixed(3)}`
    }
    return 'Vegetation greenness index compared across dates'
  }

  const ndwiMatch = /^ndwi_delta\s*\(([^)]+)\)$/i.exec(raw.trim())
  if (ndwiMatch) {
    const num = Number(ndwiMatch[1])
    if (!Number.isNaN(num)) {
      return num >= 0
        ? `Water index increased by +${num.toFixed(3)}`
        : `Water index decreased by ${num.toFixed(3)}`
    }
    return 'Water index compared across dates'
  }

  const brightMatch = /^brightness_delta\s*\(([^)]+)\)$/i.exec(raw.trim())
  if (brightMatch) {
    const num = Number(brightMatch[1])
    if (!Number.isNaN(num)) {
      return num >= 0
        ? `Surface brightness rose by +${num.toFixed(3)}`
        : `Surface brightness darkened by ${num.toFixed(3)}`
    }
    return 'Surface brightness compared across dates'
  }

  const builtMatch = /^built_up_delta\s*\(([^)]+)\)$/i.exec(raw.trim())
  if (builtMatch) {
    const num = Number(builtMatch[1])
    if (!Number.isNaN(num)) {
      return num >= 0
        ? `Built-up structural index rose by +${num.toFixed(3)}`
        : `Built-up structural index changed by ${num.toFixed(3)}`
    }
    return 'Built-up structural index compared across dates'
  }

  const embMatch = /^embedding_dist\s*\(([^)]+)\)$/i.exec(raw.trim())
  if (embMatch) {
    return `Visual scene embedding distance measured ${embMatch[1]}`
  }

  const fallbackMap: Record<string, string> = {
    ndvi_delta: 'Vegetation greenness difference across dates',
    ndwi_delta: 'Surface water index difference across dates',
    brightness_delta: 'Surface brightness difference across dates',
    built_up_delta: 'Built-up structural index difference across dates',
    embedding_distance: 'Visual scene embedding distance across dates',
  }
  return fallbackMap[raw.trim()] ?? 'Multi-spectral reflectance difference evaluated'
}

export function formatConfounderPlainLanguage(raw: string): string {
  const cloudPct = /^cloud\s+(\d+)%\s+masked$/i.exec(raw.trim())
  if (cloudPct) {
    return `Cloud covered ${cloudPct[1]}% of the area and was ignored.`
  }

  const shadowPct = /^shadow\s+(\d+)%\s+masked$/i.exec(raw.trim())
  if (shadowPct) {
    return `Cloud shadow covered ${shadowPct[1]}% of the area and was ignored.`
  }

  const lower = raw.trim().toLowerCase()
  if (lower.includes('haze')) {
    return 'Atmospheric haze brightening was detected and reduced.'
  }
  if (lower.includes('snow')) {
    return 'Transient snow-like bright patch was masked and ignored.'
  }
  if (lower.includes('registration')) {
    return 'Sub-pixel image alignment shift was corrected before comparison.'
  }
  if (lower.includes('sensor')) {
    return 'Cross-sensor radiometric calibration difference was normalised.'
  }
  if (lower.includes('seasonal')) {
    return 'Recurring seasonal vegetation cycles across years were checked.'
  }
  return raw
}

export function formatProcessingStepPlainLanguage(step: string): string {
  const trimmed = step.trim()
  const persistMatch = /^temporal_persistence_min_(\d+)_obs$/i.exec(trimmed)
  if (persistMatch) {
    return `Temporal persistence check (at least ${persistMatch[1]} later clear observations)`
  }
  const map: Record<string, string> = {
    co_registration_phase_correlation: 'Phase-correlation image alignment',
    radiometric_histogram_matching: 'Per-sensor histogram normalisation',
    quality_masks_cloud_shadow_haze_snow: 'Cloud, shadow, haze & snow-like patch masking',
    fused_index_and_embedding_evidence: 'Multi-index & embedding change evidence',
    seasonal_cycle_suppression: 'Seasonal vegetation suppression',
  }
  return map[trimmed] ?? 'Automated verification step'
}

export function formatEmbedderTier(tier?: string | null): string {
  if (!tier) return 'Unavailable'
  const map: Record<string, string> = {
    tier_a_remoteclip: 'Tier A (RemoteCLIP)',
    tier_b_openclip: 'Tier B (OpenCLIP)',
    tier_c_handcrafted: 'Tier C (Handcrafted)',
  }
  return map[tier.trim().toLowerCase()] ?? tier
}

export function formatIndexBackend(backend?: string | null): string {
  if (!backend) return 'Not indexed yet'
  const map: Record<string, string> = {
    faiss_hnsw: 'FAISS HNSW',
    numpy_cosine: 'NumPy Cosine',
  }
  return map[backend.trim().toLowerCase()] ?? backend
}

export function formatSplitName(split?: string | null): string {
  if (!split) return '—'
  const map: Record<string, string> = {
    val_only: 'Validation split',
    val: 'Validation split',
    test: 'Test split',
    train: 'Training split',
    all: 'All data',
  }
  return map[split.trim().toLowerCase()] ?? split
}

export function formatAuditEventType(evt?: string | null): string {
  if (!evt) return 'System event'
  const map: Record<string, string> = {
    'review.decision': 'Analyst decision',
    'review.undo': 'Decision undone',
    'change.analyze': 'Change analysis run',
  }
  return map[evt.trim().toLowerCase()] ?? evt
}

export function formatFeedbackMethod(method?: string | null): string {
  if (!method) return 'Similarity feedback'
  const map: Record<string, string> = {
    rocchio_hybrid: 'Rocchio similarity weighting',
  }
  return map[method.trim().toLowerCase()] ?? method
}

export function formatEntityType(entityType?: string | null): string {
  if (!entityType) return ''
  const map: Record<string, string> = {
    change_candidate: 'Change candidate',
    change_candidates: 'Change candidates batch',
  }
  return map[entityType.trim().toLowerCase()] ?? entityType
}
