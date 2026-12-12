import { useCallback, useEffect, useId, useRef, useState, type FormEvent } from 'react'
import {
  AlertTriangle,
  Calendar,
  Cloud,
  Compass,
  Filter,
  Image as ImageIcon,
  Layers,
  Map as MapIcon,
  RotateCcw,
  Search as SearchIcon,
  Sparkles,
  Upload,
  X,
} from 'lucide-react'
import {
  fetchArchiveExtent,
  searchByImageFile,
  searchByText,
  searchSimilarTile,
} from '../api/search'
import {
  Badge,
  EmptyState,
  GlassCard,
  Skeleton,
  useToast,
} from '../components'
import { SearchFootprintMap } from '../components/SearchFootprintMap'
import { IS_PREVIEW_MODE } from '../config/preview'
import type {
  ArchiveExtentResponse,
  SearchFilters,
  SearchResponse,
} from '../types/search'
import { formatEmbedderTier } from '../utils/changeLabels'

const EXAMPLE_QUERIES = [
  'newly built structures near a river',
  'large vehicle concentrations on open ground',
  'water bodies',
  'dense forest',
  'road network',
  'farmland',
]

export function SearchPage() {
  const { pushToast } = useToast()
  const filterPanelId = useId()
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const cloudSliderRef = useRef<HTMLInputElement | null>(null)

  const [queryText, setQueryText] = useState('')
  const [activeMode, setActiveMode] = useState<{
    kind: 'text' | 'tile' | 'upload'
    query?: string
    tileId?: string
    file?: File
  } | null>(null)

  const [filtersOpen, setFiltersOpen] = useState(false)
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [sensor, setSensor] = useState('')
  const [maxCloudPct, setMaxCloudPct] = useState(100)
  const [drawnBbox, setDrawnBbox] = useState<[number, number, number, number] | null>(null)
  const [drawMode, setDrawMode] = useState(false)

  const [extent, setExtent] = useState<ArchiveExtentResponse | null>(null)
  const [response, setResponse] = useState<SearchResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [hoveredTileId, setHoveredTileId] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchArchiveExtent(controller.signal)
      .then((data) => setExtent(data))
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const el = cloudSliderRef.current
    if (!el) return
    el.style.setProperty('--attr-min', '0')
    el.style.setProperty('--attr-max', '100')
    el.style.setProperty('--control-value', String(maxCloudPct))
  }, [maxCloudPct, filtersOpen])

  const buildCurrentFilters = useCallback(
    (overrides?: Partial<SearchFilters>): SearchFilters => ({
      bbox: overrides?.bbox !== undefined ? overrides.bbox : drawnBbox,
      date_from: overrides?.date_from !== undefined ? overrides.date_from : dateFrom || null,
      date_to: overrides?.date_to !== undefined ? overrides.date_to : dateTo || null,
      sensor: overrides?.sensor !== undefined ? overrides.sensor : sensor || null,
      max_cloud_fraction:
        overrides?.max_cloud_fraction !== undefined
          ? overrides.max_cloud_fraction
          : maxCloudPct / 100.0,
    }),
    [dateFrom, dateTo, drawnBbox, maxCloudPct, sensor],
  )

  const activeFilterCount =
    (dateFrom ? 1 : 0) +
    (dateTo ? 1 : 0) +
    (sensor ? 1 : 0) +
    (maxCloudPct < 100 ? 1 : 0) +
    (drawnBbox ? 1 : 0)

  const executeTextSearch = useCallback(
    async (text: string, filtersOverride?: Partial<SearchFilters>) => {
      const cleaned = text.trim()
      if (!cleaned) {
        setErrorMsg('Enter a search phrase or choose an example query.')
        return
      }
      setLoading(true)
      setErrorMsg(null)
      setActiveMode({ kind: 'text', query: cleaned })
      try {
        const res = await searchByText(cleaned, buildCurrentFilters(filtersOverride), 12)
        setResponse(res)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Search failed')
        setResponse(null)
      } finally {
        setLoading(false)
      }
    },
    [buildCurrentFilters],
  )

  const executeMoreLikeThis = useCallback(
    async (tileId: string, filtersOverride?: Partial<SearchFilters>) => {
      setLoading(true)
      setErrorMsg(null)
      setActiveMode({ kind: 'tile', tileId })
      try {
        const res = await searchSimilarTile(tileId, buildCurrentFilters(filtersOverride), 12)
        setResponse(res)
        pushToast({
          title: 'Visual similarity search complete',
          description: `Matched ${res.results.length} tiles similar to ${tileId} in ${res.latency_ms} ms.`,
          tone: 'teal',
        })
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Similarity search failed')
      } finally {
        setLoading(false)
      }
    },
    [buildCurrentFilters, pushToast],
  )

  const executeFileSearch = useCallback(
    async (file: File, filtersOverride?: Partial<SearchFilters>) => {
      setLoading(true)
      setErrorMsg(null)
      setActiveMode({ kind: 'upload', file })
      try {
        const res = await searchByImageFile(file, buildCurrentFilters(filtersOverride), 12)
        setResponse(res)
        pushToast({
          title: 'Image query complete',
          description: `Searched using ${file.name} in ${res.latency_ms} ms.`,
          tone: 'teal',
        })
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Image upload search failed')
        setResponse(null)
      } finally {
        setLoading(false)
      }
    },
    [buildCurrentFilters, pushToast],
  )

  const rerunActiveSearch = useCallback(
    (filtersOverride?: Partial<SearchFilters>) => {
      if (!activeMode) return
      if (activeMode.kind === 'text' && activeMode.query) {
        void executeTextSearch(activeMode.query, filtersOverride)
      } else if (activeMode.kind === 'tile' && activeMode.tileId) {
        void executeMoreLikeThis(activeMode.tileId, filtersOverride)
      } else if (activeMode.kind === 'upload' && activeMode.file) {
        void executeFileSearch(activeMode.file, filtersOverride)
      }
    },
    [activeMode, executeFileSearch, executeMoreLikeThis, executeTextSearch],
  )

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    void executeTextSearch(queryText)
  }

  const handleResetFilters = () => {
    setDateFrom('')
    setDateTo('')
    setSensor('')
    setMaxCloudPct(100)
    setDrawnBbox(null)
    setDrawMode(false)
    if (activeMode) {
      rerunActiveSearch({
        bbox: null,
        date_from: null,
        date_to: null,
        sensor: null,
        max_cloud_fraction: 1.0,
      })
    }
  }

  const archiveBounds: [number, number, number, number] =
    extent?.bounds ?? [500000, 2993856, 506144, 3000000]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Search
            </h1>
            <Badge tone="amber" icon={<Layers className="h-3.5 w-3.5" />}>
              Synthetic demo archive
            </Badge>
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Offline semantic and visual retrieval across indexed 256×256 satellite tiles.
          </p>
        </div>

        {response && (
          <div
            className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-2 font-mono text-xs text-slate-200"
            aria-live="polite"
          >
            <Sparkles className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
            <span>
              {response.results.length} / {response.total_candidates} matches •{' '}
              {response.latency_ms.toFixed(2)} ms • {formatEmbedderTier(response.embedder_tier)}
            </span>
          </div>
        )}
      </div>

      {/* Search bar + example chips + upload + filter drawer toggle */}
      <GlassCard className="space-y-4 p-4 sm:p-6">
        <form onSubmit={handleSubmit} className="flex flex-col gap-3 sm:flex-row">
          <div className="relative flex-1">
            <label htmlFor="search-query" className="visually-hidden">
              Search satellite tiles by natural language description
            </label>
            <SearchIcon
              className="pointer-events-none absolute top-1/2 left-4 h-5 w-5 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <input
              id="search-query"
              type="search"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder='Describe land cover or change (e.g. "newly built structures near a river")'
              className="h-12 w-full rounded-xl border border-white/15 bg-[#070B16]/80 pr-4 pl-12 text-sm text-slate-100 placeholder:text-slate-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="submit"
              disabled={loading}
              className="inline-flex h-12 items-center justify-center gap-2 rounded-xl bg-[#2DD4BF] px-5 text-sm font-semibold text-[#0B1020] transition-colors hover:bg-[#2DD4BF]/90 disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
            >
              <SearchIcon className="h-4 w-4" aria-hidden="true" />
              <span>Search</span>
            </button>

            <input
              ref={fileInputRef}
              id="image-query-upload"
              type="file"
              accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.png,.jpg,.jpeg"
              aria-label="Upload image chip for visual search"
              className="visually-hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) {
                  void executeFileSearch(file)
                }
                e.target.value = ''
              }}
            />
            <button
              type="button"
              disabled={IS_PREVIEW_MODE}
              title={
                IS_PREVIEW_MODE
                  ? 'Image upload is disabled in static preview — run TerraLens locally for uploaded chip search.'
                  : 'Upload image chip for visual search'
              }
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex h-12 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 text-sm font-medium text-slate-100 transition-colors hover:border-[#2DD4BF]/40 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Upload className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
              <span>{IS_PREVIEW_MODE ? 'Image Upload (disabled)' : 'Image Query'}</span>
            </button>

            <button
              type="button"
              aria-expanded={filtersOpen}
              aria-controls={filterPanelId}
              onClick={() => setFiltersOpen((prev) => !prev)}
              className={`inline-flex h-12 items-center gap-2 rounded-xl border px-4 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                filtersOpen || activeFilterCount > 0
                  ? 'border-[#2DD4BF]/45 bg-[#2DD4BF]/12 text-[#2DD4BF]'
                  : 'border-white/15 bg-white/5 text-slate-100 hover:bg-white/10'
              }`}
            >
              <Filter className="h-4 w-4" aria-hidden="true" />
              <span>Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ''}</span>
            </button>
          </div>
        </form>

        {/* Example query chips */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-slate-300">
              {IS_PREVIEW_MODE ? 'Precomputed queries:' : 'Examples:'}
            </span>
            {EXAMPLE_QUERIES.map((example) => {
            const isSelected =
              activeMode?.kind === 'text' && activeMode.query === example
            return (
              <button
                key={example}
                type="button"
                onClick={() => {
                  setQueryText(example)
                  void executeTextSearch(example)
                }}
                className={`rounded-full border px-3 py-1.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                  isSelected
                    ? 'border-[#2DD4BF]/50 bg-[#2DD4BF]/15 text-[#2DD4BF]'
                    : 'border-white/15 bg-white/5 text-slate-200 hover:border-[#2DD4BF]/40 hover:text-white'
                }`}
              >
                {example}
              </button>
            )
          })}
          </div>
          {IS_PREVIEW_MODE && (
            <p className="text-xs text-amber-200/90">
              Online preview serves only these 6 precomputed queries and &ldquo;More like this&rdquo; on their shown tiles. Arbitrary free-text search and image upload require the local backend.
            </p>
          )}
        </div>

        {/* Collapsible Filter Drawer */}
        {filtersOpen && (
          <section
            id={filterPanelId}
            aria-label="Search filters"
            className="grid grid-cols-1 gap-4 border-t border-white/10 pt-4 sm:grid-cols-2 lg:grid-cols-4"
          >
            <div className="space-y-2">
              <label
                htmlFor="filter-date-from"
                className="flex items-center gap-2 text-xs font-medium text-slate-200"
              >
                <Calendar className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                <span>Date From</span>
              </label>
              <input
                id="filter-date-from"
                type="date"
                value={dateFrom}
                min={extent?.date_min ?? undefined}
                max={extent?.date_max ?? undefined}
                onChange={(e) => setDateFrom(e.target.value)}
                className="h-10 w-full rounded-xl border border-white/15 bg-[#070B16]/80 px-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              />
            </div>

            <div className="space-y-2">
              <label
                htmlFor="filter-date-to"
                className="flex items-center gap-2 text-xs font-medium text-slate-200"
              >
                <Calendar className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                <span>Date To</span>
              </label>
              <input
                id="filter-date-to"
                type="date"
                value={dateTo}
                min={extent?.date_min ?? undefined}
                max={extent?.date_max ?? undefined}
                onChange={(e) => setDateTo(e.target.value)}
                className="h-10 w-full rounded-xl border border-white/15 bg-[#070B16]/80 px-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              />
            </div>

            <div className="space-y-2">
              <label
                htmlFor="filter-sensor"
                className="flex items-center gap-2 text-xs font-medium text-slate-200"
              >
                <Compass className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                <span>Sensor</span>
              </label>
              <select
                id="filter-sensor"
                value={sensor}
                onChange={(e) => setSensor(e.target.value)}
                className="h-10 w-full rounded-xl border border-white/15 bg-[#070B16]/80 px-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              >
                <option value="">All sensors</option>
                {(extent?.sensors.length ? extent.sensors : ['SensorA', 'SensorB']).map(
                  (s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ),
                )}
              </select>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="filter-cloud"
                  className="flex items-center gap-2 text-xs font-medium text-slate-200"
                >
                  <Cloud className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                  <span>Max Cloud Cover</span>
                </label>
                <span className="font-mono text-xs text-[#2DD4BF] tabular-nums">
                  {maxCloudPct}%
                </span>
              </div>
              <input
                ref={cloudSliderRef}
                id="filter-cloud"
                type="range"
                min={0}
                max={100}
                step={5}
                value={maxCloudPct}
                aria-valuetext={`${maxCloudPct}% maximum cloud fraction`}
                onChange={(e) => setMaxCloudPct(Number(e.target.value))}
                className="terralens-slider"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-3 sm:col-span-2 lg:col-span-4">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  aria-pressed={drawMode}
                  onClick={() => setDrawMode((prev) => !prev)}
                  className={`inline-flex min-h-10 items-center gap-2 rounded-xl border px-3 py-2 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                    drawMode
                      ? 'border-[#F59E0B] bg-[#F59E0B]/15 text-[#F59E0B]'
                      : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
                  }`}
                >
                  <MapIcon className="h-4 w-4" aria-hidden="true" />
                  <span>{drawMode ? 'Drawing on map (drag box)...' : 'Draw area on map'}</span>
                </button>

                {drawnBbox && (
                  <span className="inline-flex items-center gap-2 rounded-full border border-[#F59E0B]/35 bg-[#F59E0B]/12 px-3 py-1 font-mono text-xs text-[#F59E0B]">
                    <span>[{drawnBbox.join(', ')}]</span>
                    <button
                      type="button"
                      aria-label="Clear drawn bounding box"
                      onClick={() => {
                        setDrawnBbox(null)
                        rerunActiveSearch({ bbox: null })
                      }}
                      className="rounded-full p-0.5 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </span>
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleResetFilters}
                  className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Reset</span>
                </button>
                <button
                  type="button"
                  onClick={() => rerunActiveSearch()}
                  disabled={!activeMode || loading}
                  className="inline-flex min-h-10 items-center gap-2 rounded-xl bg-[#2DD4BF] px-4 py-2 text-xs font-semibold text-[#0B1020] hover:bg-[#2DD4BF]/90 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  Apply Filters
                </button>
              </div>
            </div>
          </section>
        )}
      </GlassCard>

      {errorMsg && (
        <GlassCard className="border-[#EF4444]/40 bg-[#EF4444]/10 p-4">
          <div role="alert" className="flex items-center gap-3 text-sm text-red-100">
            <AlertTriangle className="h-5 w-5 shrink-0 text-[#EF4444]" aria-hidden="true" />
            <span>{errorMsg}</span>
          </div>
        </GlassCard>
      )}

      {/* Map + Results Split Layout */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <GlassCard className="space-y-3 p-4 xl:col-span-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Tile Footprints ({extent?.crs ?? 'EPSG:32643'})
              </h2>
              <p className="text-xs text-slate-300">
                CRS.Simple local projection • No external basemap
              </p>
            </div>
            <button
              type="button"
              aria-pressed={drawMode}
              onClick={() => {
                setFiltersOpen(true)
                setDrawMode((prev) => !prev)
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                drawMode
                  ? 'border-[#F59E0B] bg-[#F59E0B]/15 text-[#F59E0B]'
                  : 'border-white/15 bg-white/5 text-slate-200 hover:bg-white/10'
              }`}
            >
              <MapIcon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{drawMode ? 'Drag to select' : 'Draw Area'}</span>
            </button>
          </div>

          <SearchFootprintMap
            archiveBounds={archiveBounds}
            results={response?.results ?? []}
            hoveredTileId={hoveredTileId}
            drawnBbox={drawnBbox}
            drawMode={drawMode}
            onHoverTile={setHoveredTileId}
            onSelectTile={(tileId) => {
              void executeMoreLikeThis(tileId)
            }}
            onBboxDrawn={(bbox) => {
              setDrawnBbox(bbox)
              setDrawMode(false)
              setFiltersOpen(true)
              rerunActiveSearch({ bbox })
            }}
          />
        </GlassCard>

        <div className="xl:col-span-7">
          {loading ? (
            <div
              aria-busy="true"
              aria-label="Loading search results"
              className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3"
            >
              {Array.from({ length: 6 }).map((_, idx) => (
                <GlassCard key={idx} className="space-y-3 p-4">
                  <Skeleton className="aspect-square w-full" />
                  <Skeleton className="h-4 w-3/4" />
                  <Skeleton className="h-3 w-1/2" />
                </GlassCard>
              ))}
            </div>
          ) : response && response.results.length > 0 ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {response.results.map((tile, rank) => {
                const scorePct = Math.max(0, Math.min(100, Math.round(tile.score * 100)))
                const isHovered = hoveredTileId === tile.tile_id
                return (
                  <GlassCard
                    key={tile.tile_id}
                    interactive
                    className={`flex flex-col overflow-hidden p-3 transition-all ${
                      isHovered ? 'border-[#F59E0B]/60 bg-white/[0.08]' : ''
                    }`}
                  >
                    <div
                      onMouseEnter={() => setHoveredTileId(tile.tile_id)}
                      onMouseLeave={() => setHoveredTileId(null)}
                      onFocus={() => setHoveredTileId(tile.tile_id)}
                      onBlur={() => setHoveredTileId(null)}
                      className="flex flex-1 flex-col gap-3"
                    >
                      <div className="relative aspect-square overflow-hidden rounded-xl border border-white/10 bg-[#070B16]">
                        <img
                          src={tile.thumbnail_url}
                          alt={`Satellite tile ${tile.tile_id} in cell ${tile.cell_id}`}
                          className="h-full w-full object-cover"
                          loading="lazy"
                        />
                        <span className="absolute top-2 left-2 rounded-md border border-white/15 bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-100">
                          #{rank + 1}
                        </span>
                        <span className="absolute top-2 right-2 rounded-md border border-[#2DD4BF]/35 bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] text-[#2DD4BF]">
                          {tile.cell_id}
                        </span>
                      </div>

                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate font-mono text-xs font-semibold text-slate-100">
                            {tile.tile_id}
                          </p>
                          <span className="font-mono text-xs font-semibold text-[#2DD4BF] tabular-nums">
                            {tile.score.toFixed(3)}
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

                        <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] text-slate-300">
                          <span>{tile.sensor}</span>
                          <span className="font-mono">{tile.acquisition_date.slice(0, 10)}</span>
                        </div>
                        <div className="flex items-center justify-between text-[11px] text-slate-300">
                          <span>Cloud {(tile.cloud_fraction * 100).toFixed(0)}%</span>
                          <span>{tile.dataset}</span>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => void executeMoreLikeThis(tile.tile_id)}
                        className="mt-auto inline-flex min-h-9 w-full items-center justify-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-100 transition-colors hover:border-[#2DD4BF]/45 hover:bg-[#2DD4BF]/12 hover:text-[#2DD4BF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                      >
                        <ImageIcon className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>More like this</span>
                      </button>
                    </div>
                  </GlassCard>
                )
              })}
            </div>
          ) : response && response.results.length === 0 ? (
            <EmptyState
              icon={<SearchIcon className="h-6 w-6" />}
              badgeLabel="0 Matching Tiles"
              title="No tiles matched your filters"
              description="Try widening the date range, increasing maximum cloud cover, clearing the drawn bounding box, or switching sensors."
              action={
                activeFilterCount > 0 ? (
                  <button
                    type="button"
                    onClick={handleResetFilters}
                    className="inline-flex min-h-10 items-center gap-2 rounded-xl bg-[#2DD4BF] px-4 py-2 text-xs font-semibold text-[#0B1020] hover:bg-[#2DD4BF]/90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Reset all filters</span>
                  </button>
                ) : undefined
              }
            />
          ) : (
            <EmptyState
              icon={<SearchIcon className="h-6 w-6" />}
              badgeLabel="FAISS HNSW • Tier C Concept + Visual Index"
              title="Search the Synthetic demo archive"
              description="Enter a natural-language description above, click an example chip, or upload a tile chip to retrieve matching regions."
            />
          )}
        </div>
      </div>
    </div>
  )
}
