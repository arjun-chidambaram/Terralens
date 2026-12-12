import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  AlertTriangle,
  Calendar,
  CheckCircle2,
  Clock,
  Crop,
  EyeOff,
  GitCompare,
  Layers,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from 'lucide-react'
import {
  fetchChangeCandidates,
  fetchChangeJobStatus,
  fetchChangeScenes,
  startChangeAnalysisJob,
} from '../api/change'
import {
  Badge,
  ConfidenceRing,
  EmptyState,
  GlassCard,
  Skeleton,
  useToast,
} from '../components'
import { AcquisitionTimeline } from '../components/AcquisitionTimeline'
import { BeforeAfterSwipe } from '../components/BeforeAfterSwipe'
import { ChangeExplorerMap } from '../components/ChangeExplorerMap'
import { IS_PREVIEW_MODE } from '../config/preview'
import type {
  ChangeAnalyzeResponse,
  ChangeCandidate,
  ChangeJobStatusResponse,
  ChangeSceneItem,
} from '../types/change'
import {
  changeTypeTone,
  formatCellName,
  formatChangeType,
  formatConfounderPlainLanguage,
  formatJobStage,
  formatProcessingStepPlainLanguage,
  formatShortDate,
  formatSignalPlainLanguage,
  formatSuppressionReason,
} from '../utils/changeLabels'

const DEFAULT_ARCHIVE_BOUNDS: [number, number, number, number] = [
  500000, 2993856, 506144, 3000000,
]

export function ChangeExplorerPage() {
  const { pushToast } = useToast()
  const shouldReduceMotion = useReducedMotion()
  const dateFromId = useId()
  const dateToId = useId()
  const suppressedToggleId = useId()

  const [scenes, setScenes] = useState<ChangeSceneItem[]>([])
  const [scenesLoading, setScenesLoading] = useState(true)
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [drawnBbox, setDrawnBbox] = useState<[number, number, number, number] | null>(null)
  const [drawMode, setDrawMode] = useState(false)

  const [candidates, setCandidates] = useState<ChangeCandidate[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [showSuppressed, setShowSuppressed] = useState(false)
  const [showMaskOverlay, setShowMaskOverlay] = useState(true)
  const [timelineIdx, setTimelineIdx] = useState(0)

  const [jobState, setJobState] = useState<ChangeJobStatusResponse | null>(null)
  const [lastRunMeta, setLastRunMeta] = useState<{
    analyzedScenes: number
    reportedCount: number
    suppressedCount: number
    cached: boolean
    latencyMs: number | null
  } | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const pollTimerRef = useRef<number | null>(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current)
      }
    }
  }, [])

  const archiveBounds = useMemo<[number, number, number, number]>(() => {
    const withBounds = scenes.find((s) => s.bounds && s.bounds.length === 4)
    return withBounds?.bounds ?? DEFAULT_ARCHIVE_BOUNDS
  }, [scenes])

  const isSyntheticArchive = useMemo(
    () =>
      scenes.length === 0 ||
      scenes.some(
        (s) =>
          s.is_synthetic ||
          s.source_label.toLowerCase().includes('synthetic'),
      ),
    [scenes],
  )

  const applyCandidatesResult = useCallback(
    (
      nextCandidates: ChangeCandidate[],
      meta?: {
        analyzedScenes: number
        reportedCount: number
        suppressedCount: number
        cached: boolean
        latencyMs: number | null
      },
    ) => {
      setCandidates(nextCandidates)
      if (meta) {
        setLastRunMeta(meta)
      }
      setSelectedId((prev) => {
        if (prev && nextCandidates.some((c) => c.id === prev)) {
          return prev
        }
        const firstReported = nextCandidates.find((c) => c.status !== 'suppressed')
        return firstReported?.id ?? nextCandidates[0]?.id ?? null
      })
    },
    [],
  )

  // Initial load: ordered acquisitions + any already-persisted candidates
  useEffect(() => {
    const controller = new AbortController()
    setScenesLoading(true)
    Promise.all([
      fetchChangeScenes(controller.signal),
      fetchChangeCandidates(true, controller.signal).catch(() => null),
    ])
      .then(([sceneRes, candRes]) => {
        if (!mountedRef.current) return
        setScenes(sceneRes.scenes)
        if (sceneRes.scenes.length > 0) {
          setDateFrom(formatShortDate(sceneRes.scenes[0].date))
          setDateTo(formatShortDate(sceneRes.scenes[sceneRes.scenes.length - 1].date))
          setTimelineIdx(0)
        }
        if (candRes && candRes.candidates.length > 0) {
          applyCandidatesResult(candRes.candidates, {
            analyzedScenes: sceneRes.count,
            reportedCount: candRes.reported_count,
            suppressedCount: candRes.suppressed_count,
            cached: false,
            latencyMs: null,
          })
        }
        setErrorMsg(null)
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (!mountedRef.current) return
        setErrorMsg(
          err instanceof Error ? err.message : 'Unable to load archive timeline.',
        )
      })
      .finally(() => {
        if (mountedRef.current) {
          setScenesLoading(false)
        }
      })

    return () => controller.abort()
  }, [applyCandidatesResult])

  const pollJob = useCallback(
    async (jobId: string) => {
      if (!mountedRef.current) return
      try {
        const status = await fetchChangeJobStatus(jobId)
        if (!mountedRef.current) return
        setJobState(status)

        if (status.status === 'completed' && status.result) {
          const res: ChangeAnalyzeResponse = status.result
          applyCandidatesResult(res.candidates, {
            analyzedScenes: res.analyzed_scenes,
            reportedCount: res.reported_count,
            suppressedCount: res.suppressed_count,
            cached: Boolean(res.cached || status.cached),
            latencyMs: res.latency_ms,
          })
          setErrorMsg(null)
          pushToast({
            tone: 'teal',
            title: res.cached
              ? 'Loaded cached change analysis'
              : 'Change analysis completed',
            description: `${res.reported_count} reported, ${res.suppressed_count} suppressed in ${res.latency_ms.toFixed(0)} ms.`,
          })
          return
        }

        if (status.status === 'failed') {
          const msg = status.error || 'Background change analysis failed.'
          setErrorMsg(msg)
          pushToast({ tone: 'red', title: 'Analysis failed', description: msg })
          return
        }

        pollTimerRef.current = window.setTimeout(() => {
          void pollJob(jobId)
        }, 250)
      } catch (err) {
        if (!mountedRef.current) return
        const msg =
          err instanceof Error ? err.message : 'Lost connection while polling job.'
        setErrorMsg(msg)
        setJobState((prev) =>
          prev
            ? {
                ...prev,
                status: 'failed',
                stage: 'failed',
                stage_label: msg,
                error: msg,
              }
            : null,
        )
      }
    },
    [applyCandidatesResult, pushToast],
  )

  const handleRunAnalysis = async () => {
    if (dateFrom && dateTo && dateFrom > dateTo) {
      setErrorMsg('Start date must be earlier than or equal to end date.')
      return
    }
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current)
      pollTimerRef.current = null
    }
    setDrawMode(false)
    setErrorMsg(null)

    try {
      const started = await startChangeAnalysisJob({
        bbox: drawnBbox,
        date_from: dateFrom || null,
        date_to: dateTo || null,
      })
      if (!mountedRef.current) return
      setJobState(started)
      void pollJob(started.job_id)
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Could not start change analysis.'
      setErrorMsg(msg)
      pushToast({ tone: 'red', title: 'Could not start analysis', description: msg })
    }
  }

  const reportedCandidates = useMemo(
    () => candidates.filter((c) => c.status !== 'suppressed'),
    [candidates],
  )
  const suppressedCandidates = useMemo(
    () => candidates.filter((c) => c.status === 'suppressed'),
    [candidates],
  )

  const selectedCandidate = useMemo(() => {
    if (!selectedId) return reportedCandidates[0] ?? null
    const found = candidates.find((c) => c.id === selectedId)
    if (!found) return reportedCandidates[0] ?? null
    if (found.status === 'suppressed' && !showSuppressed) {
      return reportedCandidates[0] ?? null
    }
    return found
  }, [candidates, reportedCandidates, selectedId, showSuppressed])

  // Synchronize timeline marker when selecting a candidate
  useEffect(() => {
    if (!selectedCandidate || scenes.length === 0) return
    const targetShort = formatShortDate(selectedCandidate.after_date)
    const idx = scenes.findIndex((s) => formatShortDate(s.date) === targetShort)
    if (idx >= 0) {
      setTimelineIdx(idx)
    }
  }, [selectedCandidate, scenes])

  const isRunning = jobState?.status === 'running'
  const progressPct = jobState ? Math.max(0, Math.min(100, jobState.percent)) : 0

  const explanation = selectedCandidate?.explanation ?? {}
  const matchingReasons = (explanation.matching_suppression_reasons ?? []).filter(Boolean)
  const primaryReason =
    selectedCandidate?.suppression_reason ?? matchingReasons[0] ?? null

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Change Explorer
            </h1>
            {isSyntheticArchive && (
              <Badge tone="amber" icon={<Layers className="h-3.5 w-3.5" />}>
                Synthetic demo archive
              </Badge>
            )}
            {lastRunMeta?.cached && (
              <Badge tone="teal" icon={<Zap className="h-3.5 w-3.5" />}>
                Cached ({lastRunMeta.latencyMs?.toFixed(1) ?? '0'} ms)
              </Badge>
            )}
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Select an area on the coordinate map and time window, run multi-temporal analysis, and audit flagged vs suppressed detections.
          </p>
        </div>

        {lastRunMeta && (
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
            <Badge tone="teal">{lastRunMeta.reportedCount} reported</Badge>
            <Badge tone="neutral">{lastRunMeta.suppressedCount} suppressed</Badge>
            {lastRunMeta.latencyMs !== null && !lastRunMeta.cached && (
              <span className="font-mono text-slate-400">
                {(lastRunMeta.latencyMs / 1000).toFixed(1)}s runtime
              </span>
            )}
          </div>
        )}
      </div>

      {/* Controls & Map Area Picker */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <GlassCard className="p-5 xl:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Analysis area & footprints
              </h2>
              <p className="text-xs text-slate-400">
                Local CRS.Simple coordinate canvas (offline, no online basemaps).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setDrawMode((prev) => !prev)}
                aria-pressed={drawMode}
                className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                  drawMode
                    ? 'border-[#F59E0B] bg-[#F59E0B]/15 text-[#F59E0B]'
                    : 'border-white/10 bg-white/5 text-slate-200 hover:border-white/25 hover:bg-white/10'
                }`}
              >
                <Crop className="h-3.5 w-3.5" aria-hidden="true" />
                {drawMode ? 'Drag box on map...' : 'Select area on map'}
              </button>
              {drawnBbox && (
                <button
                  type="button"
                  onClick={() => {
                    setDrawnBbox(null)
                    setDrawMode(false)
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-white/25 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  Full archive
                </button>
              )}
            </div>
          </div>

          {scenesLoading ? (
            <Skeleton className="h-72 w-full rounded-2xl lg:h-[360px]" />
          ) : (
            <ChangeExplorerMap
              archiveBounds={archiveBounds}
              candidates={candidates}
              selectedCandidateId={selectedCandidate?.id ?? null}
              showSuppressed={showSuppressed}
              drawnBbox={drawnBbox}
              drawMode={drawMode}
              onSelectCandidate={(id) => setSelectedId(id)}
              onBboxDrawn={(bbox) => {
                setDrawnBbox(bbox)
                setDrawMode(false)
              }}
            />
          )}

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span className="font-mono">
              {drawnBbox
                ? `Selected bounds: [${drawnBbox[0]}, ${drawnBbox[1]}] to [${drawnBbox[2]}, ${drawnBbox[3]}]`
                : `Full archive bounds: [${archiveBounds[0]}, ${archiveBounds[1]}] to [${archiveBounds[2]}, ${archiveBounds[3]}]`}
            </span>
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-[#2DD4BF]" aria-hidden="true" />
                Reported change
              </span>
              {showSuppressed && (
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm border border-dashed border-[#F59E0B] bg-[#F59E0B]/30" aria-hidden="true" />
                  Suppressed
                </span>
              )}
            </div>
          </div>
        </GlassCard>

        {/* Parameters, Run Action, & Real Job Progress */}
        <GlassCard className="flex flex-col justify-between p-5 xl:col-span-5">
          <div className="space-y-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Time window & pipeline execution
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Runs co-registration, cross-sensor normalisation, quality masks, evidence fusion, and persistence verification.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor={dateFromId}
                  className="mb-1.5 block text-xs font-medium text-slate-200"
                >
                  Baseline start date
                </label>
                <div className="relative">
                  <select
                    id={dateFromId}
                    value={dateFrom}
                    onChange={(e) => setDateFrom(e.target.value)}
                    disabled={scenesLoading || isRunning}
                    className="w-full rounded-xl border border-white/15 bg-[#070B16] px-3 py-2 font-mono text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:opacity-50"
                  >
                    {scenes.map((sc) => {
                      const d = formatShortDate(sc.date)
                      return (
                        <option key={`from-${sc.scene_id}`} value={d}>
                          {d} ({sc.sensor ?? 'Sensor'})
                        </option>
                      )
                    })}
                  </select>
                </div>
              </div>

              <div>
                <label
                  htmlFor={dateToId}
                  className="mb-1.5 block text-xs font-medium text-slate-200"
                >
                  End acquisition date
                </label>
                <div className="relative">
                  <select
                    id={dateToId}
                    value={dateTo}
                    onChange={(e) => setDateTo(e.target.value)}
                    disabled={scenesLoading || isRunning}
                    className="w-full rounded-xl border border-white/15 bg-[#070B16] px-3 py-2 font-mono text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:opacity-50"
                  >
                    {scenes.map((sc) => {
                      const d = formatShortDate(sc.date)
                      return (
                        <option key={`to-${sc.scene_id}`} value={d}>
                          {d} ({sc.sensor ?? 'Sensor'})
                        </option>
                      )
                    })}
                  </select>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/10 bg-white/[0.03] px-3.5 py-2.5">
              <div>
                <label
                  htmlFor={suppressedToggleId}
                  className="block cursor-pointer text-xs font-medium text-slate-100"
                >
                  Show suppressed false alarms
                </label>
                <span className="text-[11px] text-slate-400">
                  Audit cloud, seasonal, haze, snow-like, and single-frame candidates
                </span>
              </div>
              <button
                id={suppressedToggleId}
                type="button"
                role="switch"
                aria-checked={showSuppressed}
                onClick={() => setShowSuppressed((prev) => !prev)}
                className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                  showSuppressed
                    ? 'border-[#FBBF24] bg-[#F59E0B]'
                    : 'border-white/30 bg-white/15'
                }`}
              >
                <span className="visually-hidden">Show suppressed false alarms</span>
                <span
                  aria-hidden="true"
                  className={`inline-block h-4 w-4 rounded-full transition-transform ${
                    showSuppressed
                      ? 'translate-x-5.5 bg-[#0B1020]'
                      : 'translate-x-1 bg-slate-100'
                  }`}
                />
              </button>
            </div>

            {/* Real Backend Job Progress Bar */}
            {jobState && (
              <div
                aria-live="polite"
                className="space-y-2 rounded-xl border border-white/10 bg-[#070B16]/80 p-3.5"
              >
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-slate-100">
                    {formatJobStage(jobState.stage)}
                  </span>
                  <span className="font-mono tabular-nums text-[#2DD4BF]">
                    {progressPct}%
                  </span>
                </div>
                <div
                  role="progressbar"
                  aria-label="Change analysis progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progressPct}
                  aria-valuetext={`${progressPct}% — ${formatJobStage(jobState.stage)}`}
                  className="h-2 w-full overflow-hidden rounded-full bg-white/10"
                >
                  <div
                    className={`h-full rounded-full transition-[width] duration-300 ${
                      jobState.status === 'failed'
                        ? 'bg-[#EF4444]'
                        : jobState.cached
                          ? 'bg-[#2DD4BF]'
                          : 'bg-[#2DD4BF]'
                    }`}
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
                <p className="text-xs text-slate-300">{jobState.stage_label}</p>
              </div>
            )}

            {errorMsg && (
              <div
                role="alert"
                className="flex items-start gap-2.5 rounded-xl border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs text-slate-100"
              >
                <AlertTriangle
                  className="mt-0.5 h-4 w-4 shrink-0 text-[#EF4444]"
                  aria-hidden="true"
                />
                <span>{errorMsg}</span>
              </div>
            )}
          </div>

          <div className="mt-5 pt-3 border-t border-white/10 space-y-2">
            <button
              type="button"
              onClick={() => void handleRunAnalysis()}
              disabled={IS_PREVIEW_MODE || scenesLoading || isRunning || scenes.length < 2}
              title={
                IS_PREVIEW_MODE
                  ? 'Live change analysis is disabled in the static preview; displaying saved snapshot results.'
                  : undefined
              }
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#2DD4BF] px-4 py-2.5 text-sm font-semibold text-[#0B1020] transition-colors hover:bg-[#5EEAD4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              {IS_PREVIEW_MODE
                ? 'Run analysis (disabled in preview)'
                : isRunning
                  ? 'Analyzing time series...'
                  : 'Run analysis'}
            </button>
            {IS_PREVIEW_MODE && (
              <p className="text-xs text-amber-200/90">
                Read-only online preview: live pipeline execution is disabled. Showing the saved offline snapshot result below.
              </p>
            )}
          </div>
        </GlassCard>
      </div>

      {/* Acquisition Timeline Scrubber */}
      {scenes.length > 0 && (
        <GlassCard className="p-5">
          <AcquisitionTimeline
            scenes={scenes}
            activeIndex={timelineIdx}
            beforeDate={selectedCandidate?.before_date}
            afterDate={selectedCandidate?.after_date}
            onSelectIndex={setTimelineIdx}
          />
        </GlassCard>
      )}

      {/* Results Workspace */}
      {isRunning && candidates.length === 0 ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Skeleton className="h-80 rounded-2xl lg:col-span-4" />
          <Skeleton className="h-80 rounded-2xl lg:col-span-8" />
        </div>
      ) : candidates.length === 0 ? (
        <EmptyState
          icon={<GitCompare className="h-6 w-6" />}
          badgeLabel="Ready to analyze"
          title="No change analysis results loaded yet"
          description="Choose an area on the coordinate map and date window above, then select Run analysis to detect persistent changes and audit suppressed confounders."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Candidate Lists */}
          <div className="space-y-4 lg:col-span-4">
            <GlassCard className="p-4">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-100">
                  Reported changes ({reportedCandidates.length})
                </h2>
                <Badge tone="teal">Verified</Badge>
              </div>

              {reportedCandidates.length === 0 ? (
                <p className="rounded-xl border border-white/10 bg-white/[0.02] p-3 text-xs text-slate-400">
                  No persistent structural changes exceeded the calibrated confidence threshold for this selection.
                </p>
              ) : (
                <ul className="space-y-2" aria-label="Reported change candidates">
                  {reportedCandidates.map((cand) => {
                    const active = selectedCandidate?.id === cand.id
                    return (
                      <li key={cand.id}>
                        <button
                          type="button"
                          onClick={() => setSelectedId(cand.id)}
                          aria-current={active ? 'true' : undefined}
                          className={`w-full rounded-xl border p-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                            active
                              ? 'border-[#2DD4BF]/70 bg-[#2DD4BF]/12'
                              : 'border-white/10 bg-white/[0.03] hover:border-white/25 hover:bg-white/[0.06]'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-sm font-medium text-slate-100">
                              {formatChangeType(cand.change_type)}
                            </span>
                            <span className="font-mono text-xs font-semibold tabular-nums text-[#2DD4BF]">
                              {Math.round(cand.confidence * 100)}%
                            </span>
                          </div>
                          <div className="mt-1 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                            <span>{formatCellName(cand.cell_id)}</span>
                            <span className="font-mono tabular-nums">
                              First seen {formatShortDate(cand.after_date)}
                            </span>
                          </div>
                        </button>
                      </li>
                    )
                  })}
                </ul>
              )}
            </GlassCard>

            {showSuppressed && (
              <GlassCard className="p-4">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-100">
                    Suppressed false alarms ({suppressedCandidates.length})
                  </h2>
                  <Badge tone="amber" icon={<EyeOff className="h-3 w-3" />}>
                    Auto-suppressed
                  </Badge>
                </div>

                {suppressedCandidates.length === 0 ? (
                  <p className="rounded-xl border border-white/10 bg-white/[0.02] p-3 text-xs text-slate-400">
                    No suppressed candidates in this selection.
                  </p>
                ) : (
                  <ul className="space-y-2" aria-label="Suppressed false alarm candidates">
                    {suppressedCandidates.map((cand) => {
                      const active = selectedCandidate?.id === cand.id
                      return (
                        <li key={cand.id}>
                          <button
                            type="button"
                            onClick={() => setSelectedId(cand.id)}
                            aria-current={active ? 'true' : undefined}
                            className={`w-full rounded-xl border p-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                              active
                                ? 'border-[#F59E0B]/70 bg-[#F59E0B]/12'
                                : 'border-white/10 bg-white/[0.03] hover:border-white/25 hover:bg-white/[0.06]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-[#F59E0B]">
                                {formatSuppressionReason(cand.suppression_reason)}
                              </span>
                              <span className="font-mono text-xs tabular-nums text-slate-300">
                                {Math.round(cand.confidence * 100)}%
                              </span>
                            </div>
                            <div className="mt-1 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                              <span>{formatCellName(cand.cell_id)}</span>
                              <span className="font-mono tabular-nums">
                                Checked {formatShortDate(cand.after_date)}
                              </span>
                            </div>
                          </button>
                        </li>
                      )
                    })}
                  </ul>
                )}
              </GlassCard>
            )}
          </div>

          {/* Candidate Detail Side Panel & Visual Swipe */}
          <div className="lg:col-span-8">
            <AnimatePresence mode="wait">
              {selectedCandidate && (
                <motion.div
                  key={selectedCandidate.id}
                  initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={shouldReduceMotion ? undefined : { opacity: 0, y: -6 }}
                  transition={{ duration: shouldReduceMotion ? 0 : 0.2 }}
                  className="space-y-6"
                >
                  <GlassCard className="p-5">
                    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                      {/* Swipe imagery + Mask overlay */}
                      <div className="xl:col-span-7">
                        <BeforeAfterSwipe
                          beforeImageUrl={selectedCandidate.before_image_url}
                          afterImageUrl={selectedCandidate.after_image_url}
                          maskOverlayUrl={selectedCandidate.mask_overlay_url}
                          beforeDate={selectedCandidate.before_date}
                          afterDate={selectedCandidate.after_date}
                          showMaskOverlay={showMaskOverlay}
                          onToggleMaskOverlay={setShowMaskOverlay}
                        />
                      </div>

                      {/* Candidate Metadata, Earliest Observation Badge & ConfidenceRing */}
                      <div className="flex flex-col justify-between space-y-4 xl:col-span-5">
                        <div className="space-y-3">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge tone={changeTypeTone(selectedCandidate.change_type)}>
                              {formatChangeType(selectedCandidate.change_type)}
                            </Badge>
                            {selectedCandidate.status === 'suppressed' ? (
                              <Badge
                                tone="amber"
                                icon={<ShieldAlert className="h-3.5 w-3.5" />}
                              >
                                Suppressed: {formatSuppressionReason(primaryReason)}
                              </Badge>
                            ) : (
                              <Badge
                                tone="teal"
                                icon={<ShieldCheck className="h-3.5 w-3.5" />}
                              >
                                Reported change
                              </Badge>
                            )}
                          </div>

                          <div className="rounded-xl border border-[#2DD4BF]/25 bg-[#2DD4BF]/8 p-3">
                            <div className="flex items-center gap-2 text-xs font-semibold text-[#2DD4BF]">
                              <Clock className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Earliest supported observation</span>
                            </div>
                            <p className="mt-1 font-mono text-xs text-slate-100">
                              First seen {formatShortDate(selectedCandidate.after_date)}, last clear before{' '}
                              {formatShortDate(selectedCandidate.before_date)}
                            </p>
                          </div>

                          <div className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.03] p-3.5">
                            <div className="space-y-1 text-xs">
                              <div className="font-medium text-slate-200">
                                {formatCellName(selectedCandidate.cell_id)}
                              </div>
                              <div className="text-slate-400">
                                Supporting later clear scenes:{' '}
                                <span className="font-mono text-slate-200">
                                  {explanation.supporting_later_observations ?? 0}
                                </span>
                              </div>
                              {selectedCandidate.residual_shift_px !== null && (
                                <div className="text-slate-400">
                                  Alignment residual:{' '}
                                  <span className="font-mono text-slate-200">
                                    {selectedCandidate.residual_shift_px.toFixed(2)} px
                                  </span>
                                </div>
                              )}
                            </div>

                            <ConfidenceRing
                              value={Math.round(selectedCandidate.confidence * 100)}
                              size={72}
                              label="Confidence"
                            />
                          </div>
                        </div>

                        {/* Processing History */}
                        <div className="space-y-2 border-t border-white/10 pt-3">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                            Processing history
                          </h3>
                          <ul className="space-y-1.5">
                            {(explanation.processing_steps ?? []).map((step, i) => (
                              <li
                                key={`${step}-${i}`}
                                className="flex items-center gap-2 text-xs text-slate-200"
                              >
                                <CheckCircle2
                                  className="h-3.5 w-3.5 shrink-0 text-[#2DD4BF]"
                                  aria-hidden="true"
                                />
                                <span>{formatProcessingStepPlainLanguage(step)}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>
                  </GlassCard>

                  {/* Why Flagged / Why Not Flagged Plain-Language Explanation */}
                  <GlassCard className="p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <h2 className="text-sm font-semibold text-slate-100">
                        {selectedCandidate.status === 'suppressed'
                          ? 'Why this candidate was not flagged'
                          : 'Why this change was flagged'}
                      </h2>
                      {selectedCandidate.status === 'suppressed' &&
                        matchingReasons.length > 1 && (
                          <span className="text-xs text-slate-400">
                            Reasons matched:{' '}
                            {matchingReasons.map(formatSuppressionReason).join(' · ')}
                          </span>
                        )}
                    </div>

                    {selectedCandidate.status === 'suppressed' && (
                      <div className="mb-4 rounded-xl border border-[#F59E0B]/30 bg-[#F59E0B]/10 p-3 text-xs text-slate-100">
                        <span className="font-semibold text-[#F59E0B]">
                          Primary suppression reason:{' '}
                        </span>
                        <span>{formatSuppressionReason(primaryReason)}.</span>
                        {matchingReasons.length > 1 && (
                          <span className="ml-1 text-slate-300">
                            Additional filters triggered:{' '}
                            {matchingReasons
                              .slice(1)
                              .map(formatSuppressionReason)
                              .join(', ')}
                            .
                          </span>
                        )}
                      </div>
                    )}

                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                          Signals evaluated
                        </h3>
                        <ul className="space-y-1.5 text-xs text-slate-200">
                          {(explanation.signals_used ?? []).map((sig, idx) => (
                            <li key={`${sig}-${idx}`} className="flex items-start gap-2">
                              <Calendar
                                className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#2DD4BF]"
                                aria-hidden="true"
                              />
                              <span>{formatSignalPlainLanguage(sig)}</span>
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                          Confounders handled
                        </h3>
                        {(explanation.confounders_suppressed ?? []).length === 0 ? (
                          <p className="text-xs text-slate-400">
                            No significant confounders triggered masking in this sector.
                          </p>
                        ) : (
                          <ul className="space-y-1.5 text-xs text-slate-200">
                            {(explanation.confounders_suppressed ?? []).map(
                              (conf, idx) => (
                                <li
                                  key={`${conf}-${idx}`}
                                  className="flex items-start gap-2"
                                >
                                  <ShieldCheck
                                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F59E0B]"
                                    aria-hidden="true"
                                  />
                                  <span>{formatConfounderPlainLanguage(conf)}</span>
                                </li>
                              ),
                            )}
                          </ul>
                        )}
                      </div>
                    </div>
                  </GlassCard>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      )}
    </div>
  )
}
