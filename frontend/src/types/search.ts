export interface SearchFilters {
  bbox?: [number, number, number, number] | null
  date_from?: string | null
  date_to?: string | null
  sensor?: string | null
  max_cloud_fraction?: number | null
}

export interface SearchResultTile {
  tile_id: string
  scene_id: string
  cell_id: string
  score: number
  thumbnail_url: string
  bounds: [number, number, number, number]
  pixel_bounds: [number, number, number, number]
  crs: string
  acquisition_date: string
  sensor: string
  cloud_fraction: number
  valid_pixel_fraction: number
  dataset: string
}

export interface SearchResponse {
  query: string
  mode: 'text' | 'image'
  embedder_tier: string
  index_backend: string
  total_candidates: number
  latency_ms: number
  results: SearchResultTile[]
}

export interface ExtentTile {
  tile_id: string
  scene_id: string
  cell_id: string
  bounds: [number, number, number, number]
  sensor: string
  acquisition_date: string
  cloud_fraction: number
}

export interface ArchiveExtentResponse {
  crs: string
  bounds: [number, number, number, number]
  sensors: string[]
  date_min: string | null
  date_max: string | null
  datasets: string[]
  tiles: ExtentTile[]
}
