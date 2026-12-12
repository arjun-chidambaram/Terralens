export type NetworkStatus = 'OFFLINE' | 'ONLINE'

export interface CpuInfo {
  architecture: string
  logical_cores: number
  physical_cores: number | null
  percent: number | null
}

export interface RamInfo {
  total_mb: number | null
  available_mb: number | null
  used_mb: number | null
  percent: number | null
}

export interface NetworkCheckDetail {
  status: NetworkStatus
  checked_at?: string
  target?: string
  timeout_seconds?: number
  latency_ms?: number | null
  detail?: string
}

export interface LoadedModelInfo {
  name: string
  role?: string
  fallback?: boolean
}

export interface EmbedderInfo {
  tier?: string
  model_name?: string
  dim?: number
  checkpoint?: string | null
  fallback_active?: boolean
}

export interface SystemInfoResponse {
  service: string
  python_version: string
  platform: string
  cpu: CpuInfo
  ram: RamInfo
  loaded_models: LoadedModelInfo[]
  active_embedder_tier: string
  embedder?: EmbedderInfo
  scene_count: number
  tile_count: number
  network_status: NetworkStatus
  network_check: NetworkCheckDetail
  db_ready: boolean
  hosted_demo?: boolean
}
