import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  AlertTriangle,
  Calendar,
  Cloud,
  Compass,
  Crosshair,
  Layers,
  MapPin,
  RefreshCw,
  Satellite,
  Search,
  Sparkles,
} from 'lucide-react'
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchDiscoveryClusters, fetchSimilarSites } from '../api/discovery'
import {
  Badge,
  EmptyState,
  GlassCard,
  Skeleton,
  useToast,
} from '../components'
import type {
  DiscoveryClustersResponse,
  DiscoveryPoint,
  DiscoverySimilarResponse,
} from '../types/discovery'
import {
  formatCellName,
  formatEmbedderTier,
  formatShortDate,
} from '../utils/changeLabels'

const CLUSTER_PALETTE = [
  '#2DD4BF',
  '#F59E0B',
  '#38BDF8',
  '#A78BFA',
  '#34D399',
  '#F472B6',
  '#60A5FA',
  '#FB923C',
] as const

const OUTLIER_COLOR = '#EF4444'

function getClusterColor(clusterId: number): string {
  if (clusterId < 0) return OUTLIER_COLOR
  return CLUSTER_PALETTE[clusterId % CLUSTER_PALETTE.length]
}

interface DiscoveryTooltipProps {
  active?: boolean
  payload?: Array<{ payload?: DiscoveryPoint }>
}

function DiscoveryTooltip({ active, payload }: DiscoveryTooltipProps) {
  if (!active || !payload || payload.length === 0) return null
  const point = payload[0]?.payload
  if (!point) return null

  const color = getClusterColor(point.cluster_id)

  return (
    <div className="max-w-xs rounded-xl border border-white/15 bg-[#0F172A]/95 p-3 text-xs text-slate-100 shadow-2xl backdrop-blur-md">
      <div className="flex items-center justify-between gap-3">
        <span className="font-mono font-semibold text-slate-50">{point.tile_id}</span>
        <span
          className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/5 px-2 py-0.5 text-[11px] font-medium"
          style={{ color }}
        >
          <span
            className="h-2 w-2 rounded-full"
            style={{ backgroundColor: color }}
            aria-hidden="true"
          />
          {point.cluster_label}
        </span>
      </div>
      <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-slate-300">
        <div>
          <dt className="text-slate-400">Sector</dt>
          <dd className="font-medium text-slate-100">{formatCellName(point.cell_id)}</dd>
        </div>
        <div>
          <dt className="text-slate-400">Sensor</dt>
          <dd className="font-medium text-slate-100">{point.sensor}</dd>
        </div>
        <div>
          <dt className="text-slate-400">Captured</dt>
          <dd className="font-mono text-slate-100">{formatShortDate(point.captured_at)}</dd>
        </div>
        <div>
          <dt className="text-slate-400">Cloud</dt>
          <dd className="font-mono text-slate-100">
            {(point.cloud_fraction * 100).toFixed(1)}%
          </dd>
        </div>
      </dl>
    </div>
  )
}

interface SelectedRingShapeProps {
  cx?: number
  cy?: number
}

function SelectedRingShape({ cx, cy }: SelectedRingShapeProps) {
  if (typeof cx !== 'number' || typeof cy !== 'number') return null
  return (
    <g pointerEvents="none">
      <circle
        cx={cx}
        cy={cy}
        r={11}
        fill="none"
        stroke="#F8FAFC"
        strokeWidth={2}
      />
      <circle
        cx={cx}
        cy={cy}
        r={16}
        fill="none"
        stroke="#2DD4BF"
        strokeOpacity={0.6}
        strokeWidth={1.5}
      />
    </g>
  )
}

function TileThumbnail({
  src,
  alt,
  className = '',
}: {
  src: string
  alt: string
  className?: string
}) {
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    setFailed(false)
  }, [src])

  if (failed || !src) {
    return (
      <div
        className={`flex items-center justify-center bg-[#070B16] text-slate-400 ${className}`.trim()}
      >
        <Satellite className="h-6 w-6 opacity-60" aria-hidden="true" />
      </div>
    )
  }

  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      onError={() => setFailed(true)}
      className={`h-full w-full object-cover ${className}`.trim()}
    />
  )
}

export function DiscoveryPage() {
  const { pushToast } = useToast()
  const shouldReduceMotion = useReducedMotion()
  const tileSelectId = useId()
  const clusterFilterGroupId = useId()

  const [clustersData, setClustersData] = useState<DiscoveryClustersResponse | null>(null)
  const [clustersLoading, setClustersLoading] = useState(true)
  const [clustersError, setClustersError] = useState<string | null>(null)

  const [activeClusterId, setActiveClusterId] = useState<number | null>(null)
  const [selectedTileId, setSelectedTileId] = useState<string | null>(null)

  const [similarData, setSimilarData] = useState<DiscoverySimilarResponse | null>(null)
  const [similarLoading, setSimilarLoading] = useState(false)
  const [similarError, setSimilarError] = useState<string | null>(null)

  const clustersAbortRef = useRef<AbortController | null>(null)
  const similarAbortRef = useRef<AbortController | null>(null)

  const loadSimilarSites = useCallback(
    async (tileId: string, notifyUser = false) => {
      similarAbortRef.current?.abort()
      const controller = new AbortController()
      similarAbortRef.current = controller

      setSimilarLoading(true)
      setSimilarError(null)
      try {
        const res = await fetchSimilarSites(tileId, 8, controller.signal)
        if (controller.signal.aborted) return
        setSimilarData(res)
        if (notifyUser) {
          pushToast({
            title: 'Similar sites updated',
            description: `Found ${res.results.length} archive matches for ${tileId}.`,
            tone: 'teal',
          })
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        const message = err instanceof Error ? err.message : 'Failed to load similar sites'
        setSimilarError(message)
        if (notifyUser) {
          pushToast({
            title: 'Similarity lookup failed',
            description: message,
            tone: 'red',
          })
        }
      } finally {
        if (!controller.signal.aborted) {
          setSimilarLoading(false)
        }
      }
    },
    [pushToast],
  )

  const loadClusters = useCallback(
    async (notifyRefresh = false) => {
      clustersAbortRef.current?.abort()
      const controller = new AbortController()
      clustersAbortRef.current = controller

      setClustersLoading(true)
      setClustersError(null)
      try {
        const data = await fetchDiscoveryClusters(undefined, controller.signal)
        if (controller.signal.aborted) return
        setClustersData(data)

        if (data.points.length > 0) {
          const initialPoint = data.points[0]
          setSelectedTileId((prev) => {
            if (prev && data.points.some((p) => p.tile_id === prev)) {
              return prev
            }
            return initialPoint.tile_id
          })
        } else {
          setSelectedTileId(null)
          setSimilarData(null)
        }

        if (notifyRefresh) {
          pushToast({
            title: 'Discovery clusters refreshed',
            description: `${data.count} tiles projected via ${data.projection_method} (${data.clustering_method}).`,
            tone: 'teal',
          })
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        const message =
          err instanceof Error ? err.message : 'Failed to load discovery clusters'
        setClustersError(message)
        if (notifyRefresh) {
          pushToast({
            title: 'Discovery refresh failed',
            description: message,
            tone: 'red',
          })
        }
      } finally {
        if (!controller.signal.aborted) {
          setClustersLoading(false)
        }
      }
    },
    [pushToast],
  )

  useEffect(() => {
    void loadClusters(false)
    return () => {
      clustersAbortRef.current?.abort()
      similarAbortRef.current?.abort()
    }
  }, [loadClusters])

  const filteredPoints = useMemo(() => {
    if (!clustersData) return []
    if (activeClusterId === null) return clustersData.points
    return clustersData.points.filter((pt) => pt.cluster_id === activeClusterId)
  }, [activeClusterId, clustersData])

  const selectedPoint = useMemo(() => {
    if (!clustersData || !selectedTileId) return null
    return clustersData.points.find((pt) => pt.tile_id === selectedTileId) ?? null
  }, [clustersData, selectedTileId])

  useEffect(() => {
    if (!selectedTileId) return
    void loadSimilarSites(selectedTileId, false)
  }, [loadSimilarSites, selectedTileId])

  const handleSelectPoint = useCallback((point: DiscoveryPoint) => {
    setSelectedTileId(point.tile_id)
  }, [])

  const handleSelectClusterFilter = useCallback(
    (clusterId: number | null) => {
      setActiveClusterId(clusterId)
      if (!clustersData) return
      if (clusterId !== null) {
        const currentInCluster =
          selectedPoint && selectedPoint.cluster_id === clusterId
        if (!currentInCluster) {
          const firstInCluster = clustersData.points.find(
            (pt) => pt.cluster_id === clusterId,
          )
          if (firstInCluster) {
            setSelectedTileId(firstInCluster.tile_id)
          }
        }
      }
    },
    [clustersData, selectedPoint],
  )

  const selectedInFiltered = useMemo(() => {
    if (!selectedPoint) return []
    const exists = filteredPoints.some((pt) => pt.tile_id === selectedPoint.tile_id)
    return exists ? [selectedPoint] : []
  }, [filteredPoints, selectedPoint])

  const activeClusterSummary = useMemo(() => {
    if (!clustersData || activeClusterId === null) return null
    return (
      clustersData.clusters.find((c) => c.cluster_id === activeClusterId) ?? null
    )
  }, [activeClusterId, clustersData])

  const datasetLabel = clustersData?.dataset_label || 'Synthetic demo archive'

  const motionProps = shouldReduceMotion
    ? { initial: false as const, animate: { opacity: 1 }, transition: { duration: 0 } }
    : {
        initial: { opacity: 0, y: 8 },
        animate: { opacity: 1, y: 0 },
        transition: { duration: 0.22, ease: 'easeOut' as const },
      }

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Discovery
            </h1>
            <Badge tone="amber" icon={<Layers className="h-3.5 w-3.5" />}>
              {datasetLabel}
            </Badge>
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Unsupervised embedding clustering, anomaly isolation, and visual site similarity across the local archive.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {clustersData && clustersData.count > 0 && (
            <div
              className="flex flex-wrap items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-2 font-mono text-xs text-slate-200"
              aria-live="polite"
            >
              <Sparkles className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
              <span>
                {clustersData.count} tiles • {clustersData.clustering_method} •{' '}
                {clustersData.projection_method} •{' '}
                {formatEmbedderTier(clustersData.embedder_tier)}
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={() => void loadClusters(true)}
            disabled={clustersLoading}
            className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 py-2 text-sm font-medium text-slate-100 transition-colors hover:border-[#2DD4BF]/40 hover:bg-white/10 disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          >
            <RefreshCw
              className={`h-4 w-4 text-[#2DD4BF] ${
                clustersLoading ? 'motion-safe:animate-spin' : ''
              }`}
              aria-hidden="true"
            />
            <span>Refresh Clusters</span>
          </button>
        </div>
      </div>

      {/* Error State */}
      {clustersError && (
        <GlassCard className="border-[#EF4444]/40 bg-[#EF4444]/10 p-4">
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 text-sm text-red-100"
          >
            <div className="flex items-center gap-3">
              <AlertTriangle
                className="h-5 w-5 shrink-0 text-[#EF4444]"
                aria-hidden="true"
              />
              <span>Unable to load discovery clusters: {clustersError}</span>
            </div>
            <button
              type="button"
              onClick={() => void loadClusters(false)}
              className="inline-flex min-h-9 items-center gap-2 rounded-xl border border-[#EF4444]/40 bg-[#EF4444]/20 px-3 py-1.5 text-xs font-semibold text-red-50 transition-colors hover:bg-[#EF4444]/30 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
            >
              Retry
            </button>
          </div>
        </GlassCard>
      )}

      {/* Loading Skeletons */}
      {clustersLoading && !clustersData ? (
        <div
          aria-busy="true"
          aria-label="Loading discovery clusters"
          className="space-y-6"
        >
          <GlassCard className="space-y-4 p-5">
            <div className="flex flex-wrap gap-2">
              {Array.from({ length: 5 }).map((_, idx) => (
                <Skeleton key={idx} className="h-9 w-28 rounded-full" />
              ))}
            </div>
            <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
              <div className="space-y-3 xl:col-span-7">
                <Skeleton className="h-[380px] w-full rounded-2xl" />
                <Skeleton className="h-32 w-full rounded-xl" />
              </div>
              <div className="space-y-4 xl:col-span-5">
                <Skeleton className="aspect-square max-h-64 w-full rounded-xl" />
                <Skeleton className="h-5 w-2/3" />
                <Skeleton className="h-4 w-1/2" />
                <Skeleton className="h-11 w-full rounded-xl" />
              </div>
            </div>
          </GlassCard>
        </div>
      ) : !clustersLoading &&
        (!clustersData || clustersData.count === 0 || clustersData.points.length === 0) &&
        !clustersError ? (
        <EmptyState
          icon={<Compass className="h-6 w-6" />}
          badgeLabel={datasetLabel}
          title="No feature clusters computed yet"
          description="Ingest satellite imagery or populate the Synthetic demo archive index to compute 2D tile embedding projections and clusters."
          action={
            <button
              type="button"
              onClick={() => void loadClusters(true)}
              className="inline-flex min-h-10 items-center gap-2 rounded-xl bg-[#2DD4BF] px-4 py-2 text-xs font-semibold text-[#0B1020] hover:bg-[#2DD4BF]/90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Retry Discovery Scan</span>
            </button>
          }
        />
      ) : clustersData && clustersData.points.length > 0 ? (
        <motion.div {...motionProps} className="space-y-6">
          {/* Cluster Filter Chips */}
          <GlassCard className="space-y-3 p-4 sm:p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2
                id={clusterFilterGroupId}
                className="text-xs font-semibold tracking-wider text-slate-300 uppercase"
              >
                Cluster & Anomaly Filters
              </h2>
              {activeClusterSummary && (
                <p className="text-xs text-slate-300">
                  Dominant sensor:{' '}
                  <span className="font-semibold text-slate-100">
                    {activeClusterSummary.dominant_sensor}
                  </span>{' '}
                  • Top sector:{' '}
                  <span className="font-semibold text-slate-100">
                    {formatCellName(activeClusterSummary.top_cell)}
                  </span>
                </p>
              )}
            </div>

            <div
              role="group"
              aria-labelledby={clusterFilterGroupId}
              className="flex flex-wrap items-center gap-2"
            >
              <button
                type="button"
                aria-pressed={activeClusterId === null}
                onClick={() => handleSelectClusterFilter(null)}
                className={`inline-flex min-h-9 items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                  activeClusterId === null
                    ? 'border-[#2DD4BF]/55 bg-[#2DD4BF]/15 text-[#2DD4BF]'
                    : 'border-white/15 bg-white/5 text-slate-200 hover:border-white/30 hover:text-white'
                }`}
              >
                <span>All clusters</span>
                <span className="font-mono text-[11px] opacity-85">
                  ({clustersData.count})
                </span>
              </button>

              {clustersData.clusters.map((cluster) => {
                const isActive = activeClusterId === cluster.cluster_id
                const isOutlier = cluster.cluster_id < 0
                const color = getClusterColor(cluster.cluster_id)
                return (
                  <button
                    key={cluster.cluster_id}
                    type="button"
                    aria-pressed={isActive}
                    onClick={() => handleSelectClusterFilter(cluster.cluster_id)}
                    className={`inline-flex min-h-9 items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                      isActive
                        ? isOutlier
                          ? 'border-[#EF4444]/60 bg-[#EF4444]/18 text-red-100'
                          : 'border-[#2DD4BF]/55 bg-[#2DD4BF]/15 text-slate-50'
                        : isOutlier
                          ? 'border-[#EF4444]/30 bg-[#EF4444]/8 text-red-200 hover:border-[#EF4444]/55 hover:bg-[#EF4444]/15'
                          : 'border-white/15 bg-white/5 text-slate-200 hover:border-white/30 hover:text-white'
                    }`}
                  >
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ backgroundColor: color }}
                      aria-hidden="true"
                    />
                    <span>{cluster.label}</span>
                    <span className="font-mono text-[11px] opacity-85">
                      ({cluster.count})
                    </span>
                  </button>
                )
              })}
            </div>
          </GlassCard>

          {/* Main Split Workspace: Scatter Plot + Keyboard List | Selected Tile Preview */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="space-y-4 xl:col-span-7">
              <GlassCard className="space-y-3 p-4 sm:p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      2D Embedding Space ({clustersData.projection_method})
                    </h2>
                    <p className="text-xs text-slate-300">
                      Click any tile point or select from the list below to inspect and find similar sites.
                    </p>
                  </div>
                  <Badge tone="neutral">
                    Showing {filteredPoints.length} of {clustersData.count}
                  </Badge>
                </div>

                {filteredPoints.length === 0 ? (
                  <EmptyState
                    icon={<Compass className="h-6 w-6" />}
                    title="No points in this cluster filter"
                    description="Select another cluster chip or show all clusters to inspect projected tile embeddings."
                  />
                ) : (
                  <div
                    className="h-[360px] w-full rounded-xl border border-white/10 bg-[#070B16]/85 p-2 sm:h-[400px]"
                    role="region"
                    aria-label="2D tile embedding scatter plot"
                  >
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart
                        margin={{ top: 16, right: 20, bottom: 20, left: 4 }}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          stroke="rgba(255,255,255,0.08)"
                        />
                        <XAxis
                          type="number"
                          dataKey="x"
                          name={`${clustersData.projection_method} X`}
                          tick={{ fill: '#94A3B8', fontSize: 11 }}
                          stroke="rgba(255,255,255,0.18)"
                          tickFormatter={(value: number) => Number(value).toFixed(1)}
                        />
                        <YAxis
                          type="number"
                          dataKey="y"
                          name={`${clustersData.projection_method} Y`}
                          tick={{ fill: '#94A3B8', fontSize: 11 }}
                          stroke="rgba(255,255,255,0.18)"
                          tickFormatter={(value: number) => Number(value).toFixed(1)}
                          width={46}
                        />
                        <Tooltip
                          content={<DiscoveryTooltip />}
                          cursor={{
                            strokeDasharray: '3 3',
                            stroke: 'rgba(45, 212, 191, 0.45)',
                          }}
                        />
                        <Scatter
                          name="Archive tiles"
                          data={filteredPoints}
                          isAnimationActive={!shouldReduceMotion}
                          onClick={(item) => {
                            const payload = (
                              item as { payload?: DiscoveryPoint } | undefined
                            )?.payload
                            if (payload?.tile_id) {
                              handleSelectPoint(payload)
                            }
                          }}
                        >
                          {filteredPoints.map((pt) => {
                            const color = getClusterColor(pt.cluster_id)
                            const isSelected = selectedPoint?.tile_id === pt.tile_id
                            return (
                              <Cell
                                key={pt.tile_id}
                                fill={color}
                                fillOpacity={isSelected ? 1 : 0.82}
                                stroke={isSelected ? '#F8FAFC' : color}
                                strokeWidth={isSelected ? 2 : 1}
                                style={{ cursor: 'pointer' }}
                              />
                            )
                          })}
                        </Scatter>
                        {selectedInFiltered.length > 0 && (
                          <Scatter
                            name="Selected tile"
                            data={selectedInFiltered}
                            tooltipType="none"
                            isAnimationActive={false}
                            shape={<SelectedRingShape />}
                          />
                        )}
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                )}

                {/* Keyboard-accessible Cluster Point Selector + List */}
                <div className="space-y-3 border-t border-white/10 pt-3">
                  <div className="flex flex-wrap items-end justify-between gap-3">
                    <div className="min-w-[220px] flex-1 space-y-1.5">
                      <label
                        htmlFor={tileSelectId}
                        className="flex items-center gap-1.5 text-xs font-medium text-slate-200"
                      >
                        <Crosshair
                          className="h-3.5 w-3.5 text-[#2DD4BF]"
                          aria-hidden="true"
                        />
                        <span>Select cluster tile (keyboard accessible)</span>
                      </label>
                      <select
                        id={tileSelectId}
                        value={selectedPoint?.tile_id ?? ''}
                        onChange={(e) => {
                          const found = filteredPoints.find(
                            (pt) => pt.tile_id === e.target.value,
                          )
                          if (found) handleSelectPoint(found)
                        }}
                        className="h-10 w-full rounded-xl border border-white/15 bg-[#070B16]/85 px-3 font-mono text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                      >
                        {filteredPoints.map((pt) => (
                          <option key={pt.tile_id} value={pt.tile_id}>
                            {pt.tile_id} — {pt.cluster_label} ({formatCellName(pt.cell_id)})
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div
                    role="list"
                    aria-label="Cluster tile list"
                    className="grid max-h-52 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2"
                  >
                    {filteredPoints.map((pt) => {
                      const isSelected = selectedPoint?.tile_id === pt.tile_id
                      const color = getClusterColor(pt.cluster_id)
                      return (
                        <div key={pt.tile_id} role="listitem">
                          <button
                            type="button"
                            aria-pressed={isSelected}
                            onClick={() => handleSelectPoint(pt)}
                            className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                              isSelected
                                ? 'border-[#2DD4BF]/60 bg-[#2DD4BF]/12 text-slate-50'
                                : 'border-white/10 bg-white/[0.03] text-slate-200 hover:border-white/25 hover:bg-white/[0.07]'
                            }`}
                          >
                            <div className="flex min-w-0 items-center gap-2.5">
                              <span
                                className="h-2.5 w-2.5 shrink-0 rounded-full"
                                style={{ backgroundColor: color }}
                                aria-hidden="true"
                              />
                              <div className="min-w-0">
                                <p className="truncate font-mono text-xs font-semibold">
                                  {pt.tile_id}
                                </p>
                                <p className="truncate text-[11px] text-slate-300">
                                  {formatCellName(pt.cell_id)} • {pt.sensor}
                                </p>
                              </div>
                            </div>
                            <span className="shrink-0 font-mono text-[11px] text-slate-300">
                              {formatShortDate(pt.captured_at)}
                            </span>
                          </button>
                        </div>
                      )
                    })}
                  </div>
                </div>
              </GlassCard>
            </div>

            {/* Selected Tile Preview Panel */}
            <div className="xl:col-span-5">
              <GlassCard className="flex h-full flex-col justify-between space-y-5 p-4 sm:p-5">
                {selectedPoint ? (
                  <AnimatePresence mode="wait">
                    <motion.div
                      key={selectedPoint.tile_id}
                      initial={shouldReduceMotion ? false : { opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={shouldReduceMotion ? undefined : { opacity: 0 }}
                      transition={
                        shouldReduceMotion ? { duration: 0 } : { duration: 0.18 }
                      }
                      className="space-y-4"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div>
                          <p className="text-xs font-medium tracking-wider text-slate-300 uppercase">
                            Selected Tile Preview
                          </p>
                          <h2 className="mt-0.5 font-mono text-base font-semibold text-slate-50">
                            {selectedPoint.tile_id}
                          </h2>
                        </div>
                        <Badge
                          tone={selectedPoint.cluster_id < 0 ? 'red' : 'teal'}
                        >
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{
                                backgroundColor: getClusterColor(
                                  selectedPoint.cluster_id,
                                ),
                              }}
                              aria-hidden="true"
                            />
                            {selectedPoint.cluster_label}
                          </span>
                        </Badge>
                      </div>

                      <div className="relative aspect-[16/11] overflow-hidden rounded-xl border border-white/10 bg-[#070B16]">
                        <TileThumbnail
                          src={selectedPoint.thumbnail_url}
                          alt={`Selected satellite tile ${selectedPoint.tile_id} in ${formatCellName(selectedPoint.cell_id)}`}
                        />
                        <span className="absolute top-2.5 left-2.5 rounded-md border border-white/15 bg-[#0B1020]/85 px-2.5 py-1 font-mono text-[11px] font-medium text-slate-100">
                          {selectedPoint.cell_id}
                        </span>
                        <span className="absolute right-2.5 bottom-2.5 rounded-md border border-white/15 bg-[#0B1020]/85 px-2.5 py-1 font-mono text-[11px] text-slate-200">
                          ({selectedPoint.x.toFixed(2)}, {selectedPoint.y.toFixed(2)})
                        </span>
                      </div>

                      <dl className="grid grid-cols-2 gap-3 rounded-xl border border-white/10 bg-white/[0.03] p-3.5 text-xs">
                        <div className="space-y-0.5">
                          <dt className="flex items-center gap-1.5 text-slate-400">
                            <MapPin
                              className="h-3.5 w-3.5 text-[#2DD4BF]"
                              aria-hidden="true"
                            />
                            <span>Sector / Cell</span>
                          </dt>
                          <dd className="font-medium text-slate-100">
                            {formatCellName(selectedPoint.cell_id)}
                          </dd>
                        </div>

                        <div className="space-y-0.5">
                          <dt className="flex items-center gap-1.5 text-slate-400">
                            <Calendar
                              className="h-3.5 w-3.5 text-[#2DD4BF]"
                              aria-hidden="true"
                            />
                            <span>Acquisition Date</span>
                          </dt>
                          <dd className="font-mono font-medium text-slate-100">
                            {formatShortDate(selectedPoint.captured_at)}
                          </dd>
                        </div>

                        <div className="space-y-0.5">
                          <dt className="flex items-center gap-1.5 text-slate-400">
                            <Satellite
                              className="h-3.5 w-3.5 text-[#2DD4BF]"
                              aria-hidden="true"
                            />
                            <span>Sensor</span>
                          </dt>
                          <dd className="font-medium text-slate-100">
                            {selectedPoint.sensor}
                          </dd>
                        </div>

                        <div className="space-y-0.5">
                          <dt className="flex items-center gap-1.5 text-slate-400">
                            <Cloud
                              className="h-3.5 w-3.5 text-[#2DD4BF]"
                              aria-hidden="true"
                            />
                            <span>Cloud Cover</span>
                          </dt>
                          <dd className="font-mono font-medium text-slate-100">
                            {(selectedPoint.cloud_fraction * 100).toFixed(1)}%
                          </dd>
                        </div>
                      </dl>

                      <button
                        type="button"
                        onClick={() =>
                          void loadSimilarSites(selectedPoint.tile_id, true)
                        }
                        disabled={similarLoading}
                        className="inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-xl bg-[#2DD4BF] px-4 py-2.5 text-sm font-semibold text-[#0B1020] transition-colors hover:bg-[#2DD4BF]/90 disabled:opacity-65 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                      >
                        <Search className="h-4 w-4" aria-hidden="true" />
                        <span>
                          {similarLoading
                            ? 'Searching similar sites...'
                            : 'Find similar sites'}
                        </span>
                      </button>
                    </motion.div>
                  </AnimatePresence>
                ) : (
                  <EmptyState
                    icon={<Crosshair className="h-6 w-6" />}
                    title="Select a tile point"
                    description="Click any point in the 2D embedding plot or choose a tile from the cluster list to inspect its metadata and find similar archive sites."
                  />
                )}
              </GlassCard>
            </div>
          </div>

          {/* Ranked Similar Archive Sites */}
          <section aria-label="Similar archive sites" className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-slate-50">
                  Similar Archive Sites
                </h2>
                <p className="text-xs text-slate-300">
                  {selectedPoint
                    ? `Top visual & semantic embedding matches for ${selectedPoint.tile_id} (${formatCellName(selectedPoint.cell_id)})`
                    : 'Select a reference tile above to inspect similar archive matches.'}
                </p>
              </div>
              {similarData && (
                <Badge tone="neutral">{similarData.dataset_label}</Badge>
              )}
            </div>

            {similarError && (
              <GlassCard className="border-[#EF4444]/40 bg-[#EF4444]/10 p-4">
                <div
                  role="alert"
                  className="flex flex-wrap items-center justify-between gap-3 text-sm text-red-100"
                >
                  <div className="flex items-center gap-3">
                    <AlertTriangle
                      className="h-5 w-5 shrink-0 text-[#EF4444]"
                      aria-hidden="true"
                    />
                    <span>Unable to find similar sites: {similarError}</span>
                  </div>
                  {selectedPoint && (
                    <button
                      type="button"
                      onClick={() =>
                        void loadSimilarSites(selectedPoint.tile_id, true)
                      }
                      className="inline-flex min-h-9 items-center gap-2 rounded-xl border border-[#EF4444]/40 bg-[#EF4444]/20 px-3 py-1.5 text-xs font-semibold text-red-50 hover:bg-[#EF4444]/30 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                    >
                      Retry
                    </button>
                  )}
                </div>
              </GlassCard>
            )}

            {similarLoading ? (
              <div
                aria-busy="true"
                aria-label="Loading similar archive sites"
                className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
              >
                {Array.from({ length: 4 }).map((_, idx) => (
                  <GlassCard key={idx} className="space-y-3 p-4">
                    <Skeleton className="aspect-square w-full" />
                    <Skeleton className="h-4 w-3/4" />
                    <Skeleton className="h-3 w-1/2" />
                  </GlassCard>
                ))}
              </div>
            ) : similarData && similarData.results.length > 0 ? (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {similarData.results.map((item, idx) => {
                  const scorePct = Math.max(
                    0,
                    Math.min(100, Math.round(item.score * 100)),
                  )
                  const matchingPoint = clustersData.points.find(
                    (p) => p.tile_id === item.tile_id,
                  )
                  return (
                    <GlassCard
                      key={item.tile_id}
                      interactive
                      className="flex flex-col gap-3 p-3.5"
                    >
                      <div className="relative aspect-square overflow-hidden rounded-xl border border-white/10 bg-[#070B16]">
                        <TileThumbnail
                          src={item.thumbnail_url}
                          alt={`Similar tile ${item.tile_id} in ${formatCellName(item.cell_id)}`}
                        />
                        <span className="absolute top-2 left-2 rounded-md border border-white/15 bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-100">
                          #{idx + 1}
                        </span>
                        <span className="absolute top-2 right-2 rounded-md border border-[#2DD4BF]/35 bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] text-[#2DD4BF]">
                          {item.cell_id}
                        </span>
                      </div>

                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate font-mono text-xs font-semibold text-slate-100">
                            {item.tile_id}
                          </p>
                          <span className="font-mono text-xs font-semibold text-[#2DD4BF] tabular-nums">
                            {item.score.toFixed(3)}
                          </span>
                        </div>

                        <div
                          className="h-1.5 w-full overflow-hidden rounded-full bg-white/10"
                          aria-label={`Similarity score ${scorePct}%`}
                        >
                          <div
                            className="h-full rounded-full bg-[#2DD4BF]"
                            style={{ width: `${scorePct}%` }}
                          />
                        </div>

                        <p className="text-xs font-medium text-slate-200">
                          {formatCellName(item.cell_id)}
                        </p>

                        <div className="flex items-center justify-between gap-2 text-[11px] text-slate-300">
                          <span>{item.sensor}</span>
                          <span className="font-mono">
                            {formatShortDate(item.captured_at)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-300">
                          Cloud {(item.cloud_fraction * 100).toFixed(1)}%
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => {
                          if (matchingPoint) {
                            if (
                              activeClusterId !== null &&
                              matchingPoint.cluster_id !== activeClusterId
                            ) {
                              setActiveClusterId(null)
                            }
                            handleSelectPoint(matchingPoint)
                          } else {
                            void loadSimilarSites(item.tile_id, true)
                          }
                        }}
                        className="mt-auto inline-flex min-h-9 w-full items-center justify-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-100 transition-colors hover:border-[#2DD4BF]/45 hover:bg-[#2DD4BF]/12 hover:text-[#2DD4BF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                      >
                        <Crosshair className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>
                          {matchingPoint ? 'Inspect in cluster' : 'Find similar'}
                        </span>
                      </button>
                    </GlassCard>
                  )
                })}
              </div>
            ) : similarData && similarData.results.length === 0 ? (
              <EmptyState
                icon={<Search className="h-6 w-6" />}
                badgeLabel="0 Similar Tiles"
                title="No similar archive sites found"
                description="The local archive contains no other indexed tiles to compare against this selection."
              />
            ) : null}
          </section>
        </motion.div>
      ) : null}
    </div>
  )
}
