export interface DiscoveryClusterSummary {
  cluster_id: number
  label: string
  count: number
  dominant_sensor: string
  top_cell: string
}

export interface DiscoveryPoint {
  tile_id: string
  scene_id: string
  cell_id: string
  x: number
  y: number
  cluster_id: number
  cluster_label: string
  thumbnail_url: string
  sensor: string
  captured_at: string
  cloud_fraction: number
  bounds: [number, number, number, number]
}

export interface DiscoveryClustersResponse {
  count: number
  clustering_method: string
  projection_method: string
  embedder_tier: string
  dataset_label: string
  clusters: DiscoveryClusterSummary[]
  points: DiscoveryPoint[]
}

export interface SimilarSiteResult {
  tile_id: string
  scene_id: string
  cell_id: string
  score: number
  thumbnail_url: string
  captured_at: string
  sensor: string
  cloud_fraction: number
  bounds: [number, number, number, number]
}

export interface DiscoverySimilarResponse {
  source_type: string
  source_id: string
  reference_tile_id: string
  dataset_label: string
  results: SimilarSiteResult[]
}
