import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Calendar,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Columns2,
  Eye,
  Keyboard,
  Layers,
  ListChecks,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  XCircle,
} from 'lucide-react'
import { fetchReviewQueue, submitReviewDecision } from '../api/review'
import {
  Badge,
  ConfidenceRing,
  EmptyState,
  GlassCard,
  Skeleton,
  useToast,
} from '../components'
import { BeforeAfterSwipe } from '../components/BeforeAfterSwipe'
import { IS_PREVIEW_MODE } from '../config/preview'
import type {
  ReviewDecisionType,
  ReviewedQueueItem,
  ReviewQueueItem,
  ReviewQueueResponse,
} from '../types/review'
import {
  changeTypeTone,
  formatCellName,
  formatChangeType,
  formatConfounderPlainLanguage,
  formatFeedbackMethod,
  formatProcessingStepPlainLanguage,
  formatShortDate,
  formatSignalPlainLanguage,
} from '../utils/changeLabels'

type ComparisonViewMode = 'swipe' | 'side-by-side'

function formatFeedbackDelta(delta: number): string {
  const pct = delta * 100
  const sign = pct > 0 ? '+' : ''
  return `${sign}${pct.toFixed(1)}%`
}

function RankShiftBadge({ item }: { item: ReviewQueueItem }) {
  const shift = item.base_rank - item.rank
  if (shift > 0) {
    return (
      <span
        className="inline-flex items-center gap-0.5 rounded-full border border-[#2DD4BF]/35 bg-[#2DD4BF]/12 px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-[#2DD4BF]"
        title={`Promoted from base rank #${item.base_rank} to #${item.rank}`}
      >
        <ArrowUpRight className="h-3 w-3" aria-hidden="true" />
        +{shift}
      </span>
    )
  }
  if (shift < 0) {
    return (
      <span
        className="inline-flex items-center gap-0.5 rounded-full border border-[#F59E0B]/35 bg-[#F59E0B]/12 px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-[#F59E0B]"
        title={`Demoted from base rank #${item.base_rank} to #${item.rank}`}
      >
        <ArrowDownRight className="h-3 w-3" aria-hidden="true" />
        {shift}
      </span>
    )
  }
  return (
    <span
      className="inline-flex items-center rounded-full border border-white/15 bg-white/5 px-2 py-0.5 font-mono text-[11px] tabular-nums text-slate-300"
      title={`Unchanged from base rank #${item.base_rank}`}
    >
      = #{item.base_rank}
    </span>
  )
}

export function ReviewQueuePage() {
  const { pushToast } = useToast()
  const shouldReduceMotion = useReducedMotion()
  const noteInputId = useId()
  const sideBySideMaskId = useId()

  const [queueData, setQueueData] = useState<ReviewQueueResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [noteText, setNoteText] = useState('')
  const [showMaskOverlay, setShowMaskOverlay] = useState(true)
  const [comparisonMode, setComparisonMode] = useState<ComparisonViewMode>('swipe')
  const [submittingId, setSubmittingId] = useState<string | null>(null)
  const [undoStack, setUndoStack] = useState<string[]>([])

  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const loadQueue = useCallback(
    async (options?: {
      silent?: boolean
      preferredId?: string | null
      fallbackIndex?: number
      signal?: AbortSignal
    }) => {
      const silent = options?.silent ?? false
      if (silent) {
        setRefreshing(true)
      } else {
        setLoading(true)
      }
      try {
        const data = await fetchReviewQueue(options?.signal)
        if (!mountedRef.current) return
        setQueueData(data)
        setErrorMsg(null)
        setSelectedId((prev) => {
          if (
            options?.preferredId &&
            data.items.some((item) => item.id === options.preferredId)
          ) {
            return options.preferredId
          }
          if (prev && data.items.some((item) => item.id === prev)) {
            return prev
          }
          if (
            options?.fallbackIndex !== undefined &&
            data.items.length > 0
          ) {
            const clamped = Math.max(
              0,
              Math.min(data.items.length - 1, options.fallbackIndex),
            )
            return data.items[clamped]?.id ?? null
          }
          return data.items[0]?.id ?? null
        })
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (!mountedRef.current) return
        const msg =
          err instanceof Error ? err.message : 'Unable to load review queue.'
        setErrorMsg(msg)
      } finally {
        if (mountedRef.current) {
          setLoading(false)
          setRefreshing(false)
        }
      }
    },
    [],
  )

  useEffect(() => {
    const controller = new AbortController()
    void loadQueue({ signal: controller.signal })
    return () => controller.abort()
  }, [loadQueue])

  const items = queueData?.items ?? []
  const reviewedItems = queueData?.reviewed_items ?? []
  const feedbackActive = Boolean(queueData?.feedback_active)
  const datasetLabel = queueData?.dataset_label || 'Synthetic demo archive'

  const activeIndex = useMemo(() => {
    if (items.length === 0) return -1
    if (!selectedId) return 0
    const idx = items.findIndex((item) => item.id === selectedId)
    return idx >= 0 ? idx : 0
  }, [items, selectedId])

  const activeCandidate: ReviewQueueItem | null =
    activeIndex >= 0 ? (items[activeIndex] ?? null) : null

  const lastUndoTargetId = useMemo(() => {
    for (const id of undoStack) {
      if (reviewedItems.some((item) => item.id === id)) {
        return id
      }
    }
    return reviewedItems[0]?.id ?? null
  }, [reviewedItems, undoStack])

  const handleSelectPrev = useCallback(() => {
    if (items.length === 0) return
    const nextIdx = Math.max(0, activeIndex - 1)
    setSelectedId(items[nextIdx]?.id ?? null)
  }, [activeIndex, items])

  const handleSelectNext = useCallback(() => {
    if (items.length === 0) return
    const nextIdx = Math.min(items.length - 1, activeIndex + 1)
    setSelectedId(items[nextIdx]?.id ?? null)
  }, [activeIndex, items])

  const handleDecision = useCallback(
    async (
      candidateId: string,
      decision: ReviewDecisionType,
      explicitNote?: string,
    ) => {
      if (submittingId !== null) return
      setSubmittingId(candidateId)
      setErrorMsg(null)

      const currentIdx = items.findIndex((item) => item.id === candidateId)

      try {
        const res = await submitReviewDecision(candidateId, {
          decision,
          note: decision === 'undo' ? undefined : explicitNote,
        })
        if (!mountedRef.current) return

        if (decision === 'undo') {
          setUndoStack((prev) => prev.filter((id) => id !== candidateId))
          await loadQueue({ silent: true, preferredId: candidateId })
          pushToast({
            tone: 'amber',
            title: 'Decision reverted',
            description: `${formatChangeType(res.candidate.change_type)} in ${formatCellName(res.candidate.cell_id)} returned to ${res.status}.`,
          })
        } else {
          setUndoStack((prev) => [
            candidateId,
            ...prev.filter((id) => id !== candidateId),
          ])
          setNoteText('')
          await loadQueue({
            silent: true,
            fallbackIndex: currentIdx >= 0 ? currentIdx : 0,
          })
          pushToast({
            tone: decision === 'confirm' ? 'teal' : 'red',
            title:
              decision === 'confirm'
                ? 'Candidate confirmed'
                : 'Candidate rejected',
            description: `${formatChangeType(res.candidate.change_type)} in ${formatCellName(res.candidate.cell_id)} recorded in audit log.`,
          })
        }
      } catch (err) {
        if (!mountedRef.current) return
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to submit review decision.'
        setErrorMsg(msg)
        pushToast({
          tone: 'red',
          title: 'Review action failed',
          description: msg,
        })
      } finally {
        if (mountedRef.current) {
          setSubmittingId(null)
        }
      }
    },
    [items, loadQueue, pushToast, submittingId],
  )

  // Clean keyboard shortcuts: A=Confirm, R=Reject, J=Next, K=Previous
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey ||
        event.repeat
      ) {
        return
      }

      const target = event.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable ||
          Boolean(
            target.closest('input, textarea, select, [contenteditable="true"]'),
          ))
      ) {
        return
      }

      const key = event.key.toLowerCase()
      if (key === 'j') {
        if (items.length > 0) {
          event.preventDefault()
          handleSelectNext()
        }
      } else if (key === 'k') {
        if (items.length > 0) {
          event.preventDefault()
          handleSelectPrev()
        }
      } else if (key === 'a') {
        if (!IS_PREVIEW_MODE && activeCandidate && submittingId === null) {
          event.preventDefault()
          void handleDecision(activeCandidate.id, 'confirm', noteText)
        }
      } else if (key === 'r') {
        if (!IS_PREVIEW_MODE && activeCandidate && submittingId === null) {
          event.preventDefault()
          void handleDecision(activeCandidate.id, 'reject', noteText)
        }
      }
    }

    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    activeCandidate,
    handleDecision,
    handleSelectNext,
    handleSelectPrev,
    items.length,
    noteText,
    submittingId,
  ])

  const explanation = activeCandidate?.explanation ?? {}
  const signalsUsed = explanation.signals_used ?? []
  const confoundersSuppressed = explanation.confounders_suppressed ?? []
  const processingSteps = explanation.processing_steps ?? []

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Review Queue
            </h1>
            <Badge tone="amber" icon={<Layers className="h-3.5 w-3.5" />}>
              {datasetLabel}
            </Badge>
            {queueData && (
              <Badge
                tone={feedbackActive ? 'teal' : 'neutral'}
                icon={<Sparkles className="h-3.5 w-3.5" />}
              >
                {feedbackActive
                  ? `Feedback re-ranking active (${formatFeedbackMethod(queueData.feedback_method)})`
                  : 'Base confidence order'}
              </Badge>
            )}
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Triage pending multi-temporal change detections with visual evidence, Rocchio relevance feedback re-ranking, and audited undo support.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {queueData && (
            <>
              <Badge tone="neutral">{queueData.count} pending</Badge>
              <Badge tone="teal">{queueData.confirmed_count} confirmed</Badge>
              <Badge tone="red">{queueData.rejected_count} rejected</Badge>
            </>
          )}
          {lastUndoTargetId && (
            <button
              type="button"
              onClick={() => void handleDecision(lastUndoTargetId, 'undo')}
              disabled={submittingId !== null}
              className="inline-flex min-h-9 items-center gap-1.5 rounded-xl border border-[#F59E0B]/40 bg-[#F59E0B]/12 px-3 py-1.5 text-xs font-medium text-[#F59E0B] transition-colors hover:bg-[#F59E0B]/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Undo last</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => void loadQueue({ silent: true })}
            disabled={loading || refreshing}
            className="inline-flex min-h-9 items-center gap-1.5 rounded-xl border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-[#2DD4BF]/40 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 text-[#2DD4BF] ${refreshing ? 'motion-safe:animate-spin' : ''}`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Keyboard Shortcut Chips */}
      <GlassCard className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
          <Keyboard className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
          <span>Analyst triage shortcuts</span>
          <span className="hidden text-slate-400 sm:inline">
            (paused while typing in notes)
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-[#2DD4BF]/30 bg-[#2DD4BF]/10 px-2.5 py-1 text-slate-100">
            <kbd className="rounded bg-[#0B1020] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#2DD4BF]">
              A
            </kbd>
            <span>Confirm</span>
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-[#EF4444]/30 bg-[#EF4444]/10 px-2.5 py-1 text-slate-100">
            <kbd className="rounded bg-[#0B1020] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#FCA5A5]">
              R
            </kbd>
            <span>Reject</span>
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1 text-slate-200">
            <kbd className="rounded bg-[#0B1020] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-slate-100">
              J
            </kbd>
            <span>Next</span>
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1 text-slate-200">
            <kbd className="rounded bg-[#0B1020] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-slate-100">
              K
            </kbd>
            <span>Previous</span>
          </span>
        </div>
      </GlassCard>

      {/* Error Alert */}
      {errorMsg && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#EF4444]/40 bg-[#EF4444]/10 p-4 text-sm text-slate-100"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle
              className="mt-0.5 h-5 w-5 shrink-0 text-[#EF4444]"
              aria-hidden="true"
            />
            <span>{errorMsg}</span>
          </div>
          <button
            type="button"
            onClick={() => void loadQueue()}
            className="rounded-xl border border-[#EF4444]/40 bg-[#EF4444]/15 px-3 py-1.5 text-xs font-medium text-red-100 hover:bg-[#EF4444]/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          >
            Retry
          </button>
        </div>
      )}

      {/* Loading Skeletons */}
      {loading && !queueData ? (
        <div
          aria-busy="true"
          aria-label="Loading review queue"
          className="grid grid-cols-1 gap-6 lg:grid-cols-12"
        >
          <GlassCard className="space-y-3 p-4 lg:col-span-4">
            <Skeleton className="h-5 w-40" />
            <Skeleton className="h-20 w-full rounded-xl" />
            <Skeleton className="h-20 w-full rounded-xl" />
            <Skeleton className="h-20 w-full rounded-xl" />
          </GlassCard>
          <GlassCard className="space-y-4 p-5 lg:col-span-8">
            <div className="flex items-center justify-between">
              <Skeleton className="h-6 w-56" />
              <Skeleton className="h-8 w-32 rounded-xl" />
            </div>
            <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
              <Skeleton className="aspect-square w-full rounded-2xl xl:col-span-7" />
              <div className="space-y-4 xl:col-span-5">
                <Skeleton className="h-24 w-full rounded-xl" />
                <Skeleton className="h-28 w-full rounded-xl" />
                <Skeleton className="h-24 w-full rounded-xl" />
              </div>
            </div>
          </GlassCard>
        </div>
      ) : items.length === 0 && reviewedItems.length === 0 ? (
        <EmptyState
          icon={<ListChecks className="h-6 w-6" />}
          badgeLabel="0 Pending Candidates"
          title="No candidates in the review queue"
          description="Run multi-temporal analysis in Change Explorer to detect persistent change candidates, then return here to confirm or reject them."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Column: Ranked Card Stack & Recently Reviewed */}
          <div className="space-y-4 lg:col-span-4">
            <GlassCard className="p-4">
              <div className="mb-3 flex items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Ranked candidates ({items.length})
                </h2>
                <Badge tone={feedbackActive ? 'teal' : 'neutral'}>
                  {feedbackActive ? 'Rocchio ranked' : 'Confidence order'}
                </Badge>
              </div>

              {items.length === 0 ? (
                <p className="rounded-xl border border-white/10 bg-white/[0.02] p-3 text-xs text-slate-300">
                  All pending candidates have been triaged. Use Undo below or in the header to reopen a reviewed candidate.
                </p>
              ) : (
                <ul className="space-y-2.5" aria-label="Pending review candidates">
                  {items.map((item) => {
                    const active = activeCandidate?.id === item.id
                    const displayScorePct = Math.round(
                      (feedbackActive ? item.reranked_score : item.base_confidence) *
                        100,
                    )
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          onClick={() => setSelectedId(item.id)}
                          aria-current={active ? 'true' : undefined}
                          className={`w-full rounded-xl border p-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                            active
                              ? 'border-[#2DD4BF]/70 bg-[#2DD4BF]/12'
                              : 'border-white/10 bg-white/[0.03] hover:border-white/25 hover:bg-white/[0.06]'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex min-w-0 items-center gap-2">
                              <span className="inline-flex h-6 min-w-6 items-center justify-center rounded-lg border border-white/15 bg-[#0B1020] px-1.5 font-mono text-xs font-semibold tabular-nums text-slate-100">
                                #{item.rank}
                              </span>
                              <span className="truncate text-sm font-medium text-slate-100">
                                {formatChangeType(item.change_type)}
                              </span>
                            </div>
                            <span className="shrink-0 font-mono text-xs font-semibold tabular-nums text-[#2DD4BF]">
                              {displayScorePct}%
                            </span>
                          </div>

                          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
                            <span>{formatCellName(item.cell_id)}</span>
                            <span className="font-mono text-[11px] tabular-nums text-slate-400">
                              First seen {formatShortDate(item.after_date)}
                            </span>
                          </div>

                          {feedbackActive && (
                            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-2 text-[11px]">
                              <div className="flex items-center gap-1.5 text-slate-300">
                                <span>Base {Math.round(item.base_confidence * 100)}%</span>
                                <span
                                  className={`font-mono tabular-nums ${
                                    item.feedback_delta > 0
                                      ? 'text-[#2DD4BF]'
                                      : item.feedback_delta < 0
                                        ? 'text-[#F59E0B]'
                                        : 'text-slate-400'
                                  }`}
                                >
                                  ({formatFeedbackDelta(item.feedback_delta)})
                                </span>
                              </div>
                              <RankShiftBadge item={item} />
                            </div>
                          )}
                        </button>
                      </li>
                    )
                  })}
                </ul>
              )}
            </GlassCard>

            {/* Recently Reviewed Items with Individual Undo */}
            {reviewedItems.length > 0 && (
              <GlassCard className="p-4">
                <div className="mb-3 flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-100">
                    Recently reviewed ({reviewedItems.length})
                  </h2>
                  <Badge tone="neutral">Audited</Badge>
                </div>
                <ul className="space-y-2" aria-label="Recently reviewed candidates">
                  {reviewedItems.map((rev: ReviewedQueueItem) => (
                    <li
                      key={rev.id}
                      className="rounded-xl border border-white/10 bg-white/[0.03] p-3"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge
                              tone={rev.decision === 'confirm' ? 'teal' : 'red'}
                            >
                              {rev.decision === 'confirm'
                                ? 'Confirmed'
                                : 'Rejected'}
                            </Badge>
                            <span className="truncate text-xs font-medium text-slate-100">
                              {formatChangeType(rev.change_type)}
                            </span>
                          </div>
                          <p className="mt-1 text-xs text-slate-400">
                            {formatCellName(rev.cell_id)} •{' '}
                            <span className="font-mono">
                              {formatShortDate(rev.after_date)}
                            </span>
                          </p>
                          {rev.notes && (
                            <p className="mt-1.5 line-clamp-2 rounded-lg border border-white/10 bg-[#0B1020]/60 px-2 py-1 text-[11px] text-slate-300">
                              {rev.notes}
                            </p>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => void handleDecision(rev.id, 'undo')}
                          disabled={submittingId !== null}
                          aria-label={`Undo decision for ${formatChangeType(rev.change_type)} in ${formatCellName(rev.cell_id)}`}
                          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1 text-xs font-medium text-slate-200 transition-colors hover:border-[#F59E0B]/50 hover:bg-[#F59E0B]/15 hover:text-[#F59E0B] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          <RotateCcw className="h-3 w-3" aria-hidden="true" />
                          <span>Undo</span>
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>
              </GlassCard>
            )}
          </div>

          {/* Right Column: Active Review Workspace */}
          <div className="lg:col-span-8">
            {!activeCandidate ? (
              <EmptyState
                icon={<CheckCircle2 className="h-6 w-6" />}
                badgeLabel="0 Pending Candidates"
                title="Queue complete"
                description="Every pending candidate has been reviewed and logged. Select Undo on any recently reviewed item to revisit your decision."
                action={
                  lastUndoTargetId ? (
                    <button
                      type="button"
                      onClick={() => void handleDecision(lastUndoTargetId, 'undo')}
                      disabled={submittingId !== null}
                      className="inline-flex items-center gap-2 rounded-xl border border-[#F59E0B]/40 bg-[#F59E0B]/15 px-4 py-2 text-sm font-medium text-[#F59E0B] transition-colors hover:bg-[#F59E0B]/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                    >
                      <RotateCcw className="h-4 w-4" aria-hidden="true" />
                      <span>Undo last decision</span>
                    </button>
                  ) : undefined
                }
              />
            ) : (
              <AnimatePresence mode="wait">
                <motion.div
                  key={activeCandidate.id}
                  initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={shouldReduceMotion ? undefined : { opacity: 0, y: -6 }}
                  transition={{ duration: shouldReduceMotion ? 0 : 0.18 }}
                  className="space-y-6"
                >
                  {/* Active Candidate Header & Navigation */}
                  <GlassCard className="p-5">
                    <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
                      <div className="flex flex-wrap items-center gap-2.5">
                        <span className="inline-flex items-center rounded-xl border border-[#2DD4BF]/35 bg-[#2DD4BF]/12 px-2.5 py-1 font-mono text-xs font-semibold tabular-nums text-[#2DD4BF]">
                          Rank #{activeCandidate.rank} of {items.length}
                        </span>
                        <Badge tone={changeTypeTone(activeCandidate.change_type)}>
                          {formatChangeType(activeCandidate.change_type)}
                        </Badge>
                        {feedbackActive && <RankShiftBadge item={activeCandidate} />}
                        <span className="font-mono text-xs text-slate-400">
                          {activeCandidate.id}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={handleSelectPrev}
                          disabled={activeIndex <= 0}
                          aria-label="Previous candidate (K)"
                          className="inline-flex min-h-9 items-center gap-1 rounded-xl border border-white/15 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          <ChevronLeft className="h-4 w-4" aria-hidden="true" />
                          <span>Prev</span>
                          <kbd className="ml-0.5 rounded bg-[#0B1020] px-1 py-0.5 font-mono text-[10px] text-slate-300">
                            K
                          </kbd>
                        </button>
                        <button
                          type="button"
                          onClick={handleSelectNext}
                          disabled={activeIndex >= items.length - 1}
                          aria-label="Next candidate (J)"
                          className="inline-flex min-h-9 items-center gap-1 rounded-xl border border-white/15 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          <span>Next</span>
                          <kbd className="ml-0.5 rounded bg-[#0B1020] px-1 py-0.5 font-mono text-[10px] text-slate-300">
                            J
                          </kbd>
                          <ChevronRight className="h-4 w-4" aria-hidden="true" />
                        </button>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                      {/* Visual Evidence Comparison */}
                      <div className="space-y-3 xl:col-span-7">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h2 className="text-sm font-semibold text-slate-100">
                            Visual evidence comparison
                          </h2>
                          <div
                            role="group"
                            aria-label="Comparison view mode"
                            className="inline-flex rounded-xl border border-white/10 bg-[#070B16] p-0.5 text-xs"
                          >
                            <button
                              type="button"
                              onClick={() => setComparisonMode('swipe')}
                              aria-pressed={comparisonMode === 'swipe'}
                              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                                comparisonMode === 'swipe'
                                  ? 'bg-[#2DD4BF]/20 text-[#2DD4BF]'
                                  : 'text-slate-300 hover:text-slate-100'
                              }`}
                            >
                              <SlidersHorizontal
                                className="h-3.5 w-3.5"
                                aria-hidden="true"
                              />
                              <span>Swipe</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => setComparisonMode('side-by-side')}
                              aria-pressed={comparisonMode === 'side-by-side'}
                              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                                comparisonMode === 'side-by-side'
                                  ? 'bg-[#2DD4BF]/20 text-[#2DD4BF]'
                                  : 'text-slate-300 hover:text-slate-100'
                              }`}
                            >
                              <Columns2 className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Side-by-side</span>
                            </button>
                          </div>
                        </div>

                        {comparisonMode === 'swipe' ? (
                          <BeforeAfterSwipe
                            beforeImageUrl={activeCandidate.before_image_url}
                            afterImageUrl={activeCandidate.after_image_url}
                            maskOverlayUrl={activeCandidate.mask_overlay_url}
                            beforeDate={activeCandidate.before_date}
                            afterDate={activeCandidate.after_date}
                            showMaskOverlay={showMaskOverlay}
                            onToggleMaskOverlay={setShowMaskOverlay}
                          />
                        ) : (
                          <div className="space-y-3">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="text-xs text-slate-300">
                                Compare baseline vs earliest detection frame
                              </span>
                              <label
                                htmlFor={sideBySideMaskId}
                                className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-white/20 hover:bg-white/10"
                              >
                                <input
                                  id={sideBySideMaskId}
                                  type="checkbox"
                                  checked={showMaskOverlay}
                                  onChange={(e) =>
                                    setShowMaskOverlay(e.target.checked)
                                  }
                                  className="h-4 w-4 rounded border-white/25 bg-[#0B1020] accent-[#2DD4BF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                                />
                                <span>Change mask overlay</span>
                              </label>
                            </div>
                            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                              <figure className="overflow-hidden rounded-2xl border border-white/10 bg-[#070B16]">
                                <div className="relative aspect-square w-full">
                                  <img
                                    src={activeCandidate.before_image_url}
                                    alt={`Before imagery acquired ${formatShortDate(activeCandidate.before_date)}`}
                                    className="h-full w-full object-cover"
                                  />
                                  <span className="absolute top-2.5 left-2.5 rounded-lg bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-100 backdrop-blur">
                                    Before • {formatShortDate(activeCandidate.before_date)}
                                  </span>
                                </div>
                              </figure>
                              <figure className="overflow-hidden rounded-2xl border border-white/10 bg-[#070B16]">
                                <div className="relative aspect-square w-full">
                                  <img
                                    src={activeCandidate.after_image_url}
                                    alt={`After imagery acquired ${formatShortDate(activeCandidate.after_date)}`}
                                    className="h-full w-full object-cover"
                                  />
                                  {showMaskOverlay && (
                                    <img
                                      src={activeCandidate.mask_overlay_url}
                                      alt="Detected change pixel mask overlay"
                                      className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-80 mix-blend-screen"
                                    />
                                  )}
                                  <span className="absolute top-2.5 left-2.5 rounded-lg bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] font-medium text-[#2DD4BF] backdrop-blur">
                                    After • {formatShortDate(activeCandidate.after_date)}
                                  </span>
                                  {showMaskOverlay && (
                                    <span className="absolute right-2.5 bottom-2.5 inline-flex items-center gap-1 rounded-lg bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[10px] text-slate-200 backdrop-blur">
                                      <Eye className="h-3 w-3 text-[#2DD4BF]" aria-hidden="true" />
                                      Mask on
                                    </span>
                                  )}
                                </div>
                              </figure>
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Scores, Dates, Sector Metadata & Processing History */}
                      <div className="flex flex-col justify-between space-y-4 xl:col-span-5">
                        <div className="space-y-3">
                          {/* Confidence & Rocchio Score */}
                          <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                            <div className="flex flex-wrap items-center justify-around gap-4">
                              <ConfidenceRing
                                value={Math.round(
                                  activeCandidate.base_confidence * 100,
                                )}
                                size={72}
                                label="Calibrated"
                              />
                              {feedbackActive && (
                                <ConfidenceRing
                                  value={Math.round(
                                    activeCandidate.reranked_score * 100,
                                  )}
                                  size={72}
                                  label="Rocchio score"
                                />
                              )}
                            </div>

                            {feedbackActive && (
                              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-2.5 text-xs">
                                <span className="text-slate-300">
                                  Feedback shift:{' '}
                                  <span
                                    className={`font-mono font-semibold tabular-nums ${
                                      activeCandidate.feedback_delta > 0
                                        ? 'text-[#2DD4BF]'
                                        : activeCandidate.feedback_delta < 0
                                          ? 'text-[#F59E0B]'
                                          : 'text-slate-200'
                                    }`}
                                  >
                                    {formatFeedbackDelta(
                                      activeCandidate.feedback_delta,
                                    )}
                                  </span>
                                </span>
                                <span className="font-mono text-slate-300 tabular-nums">
                                  Base #{activeCandidate.base_rank} → #{activeCandidate.rank}
                                </span>
                              </div>
                            )}
                          </div>

                          {/* Earliest Observation Dates */}
                          <div className="rounded-xl border border-[#2DD4BF]/25 bg-[#2DD4BF]/8 p-3">
                            <div className="flex items-center gap-2 text-xs font-semibold text-[#2DD4BF]">
                              <Clock className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Earliest supported observation</span>
                            </div>
                            <p className="mt-1 font-mono text-xs text-slate-100">
                              First seen {formatShortDate(activeCandidate.after_date)}, last clear before{' '}
                              {formatShortDate(activeCandidate.before_date)}
                            </p>
                          </div>

                          {/* Sector & Scene Metadata */}
                          <dl className="grid grid-cols-2 gap-2.5 rounded-xl border border-white/10 bg-white/[0.03] p-3.5 text-xs">
                            <div className="col-span-2">
                              <dt className="text-slate-400">Sector</dt>
                              <dd className="mt-0.5 font-medium text-slate-100">
                                {formatCellName(activeCandidate.cell_id)}{' '}
                                <span className="font-mono text-slate-400">
                                  ({activeCandidate.cell_id})
                                </span>
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-400">Later clear scenes</dt>
                              <dd className="mt-0.5 font-mono text-slate-100 tabular-nums">
                                {explanation.supporting_later_observations ?? '—'}
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-400">Alignment residual</dt>
                              <dd className="mt-0.5 font-mono text-slate-100 tabular-nums">
                                {activeCandidate.residual_shift_px !== null
                                  ? `${activeCandidate.residual_shift_px.toFixed(2)} px`
                                  : '—'}
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-400">Change score</dt>
                              <dd className="mt-0.5 font-mono text-slate-100 tabular-nums">
                                {activeCandidate.change_score.toFixed(3)}
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-400">Area</dt>
                              <dd className="mt-0.5 font-mono text-slate-100 tabular-nums">
                                {explanation.blob_area_px !== undefined
                                  ? `${explanation.blob_area_px} px`
                                  : '—'}
                              </dd>
                            </div>
                          </dl>
                        </div>

                        {/* Processing History */}
                        <div className="space-y-2 border-t border-white/10 pt-3">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                            Processing history
                          </h3>
                          {processingSteps.length === 0 ? (
                            <p className="text-xs text-slate-400">
                              No processing steps recorded on this candidate.
                            </p>
                          ) : (
                            <ul className="space-y-1.5">
                              {processingSteps.map((step, idx) => (
                                <li
                                  key={`${step}-${idx}`}
                                  className="flex items-center gap-2 text-xs text-slate-200"
                                >
                                  <CheckCircle2
                                    className="h-3.5 w-3.5 shrink-0 text-[#2DD4BF]"
                                    aria-hidden="true"
                                  />
                                  <span>
                                    {formatProcessingStepPlainLanguage(step)}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      </div>
                    </div>
                  </GlassCard>

                  {/* Analyst Decision & Note Panel */}
                  <GlassCard className="p-5">
                    <div className="space-y-4">
                      <div>
                        <label
                          htmlFor={noteInputId}
                          className="block text-xs font-semibold uppercase tracking-wider text-slate-200"
                        >
                          Analyst verification note (optional)
                        </label>
                        <textarea
                          id={noteInputId}
                          rows={2}
                          maxLength={1000}
                          value={noteText}
                          onChange={(e) => setNoteText(e.target.value)}
                          disabled={IS_PREVIEW_MODE || submittingId !== null}
                          placeholder={
                            IS_PREVIEW_MODE
                              ? 'Read-only preview — analyst notes and review mutations require the local backend.'
                              : 'Document rationale for confirmation or rejection (stored in the append-only audit log)...'
                          }
                          className="mt-2 w-full rounded-xl border border-white/15 bg-[#070B16] px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:opacity-50"
                        />
                      </div>

                      {IS_PREVIEW_MODE && (
                        <p className="rounded-xl border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-3 py-2 text-xs text-amber-100">
                          Read-only online preview: Confirm, Reject, and Undo are disabled because static hosting has no writeable SQLite audit backend. You can still inspect all candidates with Prev/Next (K/J).
                        </p>
                      )}

                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex flex-wrap items-center gap-3">
                          <button
                            type="button"
                            onClick={() =>
                              void handleDecision(
                                activeCandidate.id,
                                'confirm',
                                noteText,
                              )
                            }
                            disabled={IS_PREVIEW_MODE || submittingId !== null}
                            className="inline-flex min-h-10 items-center gap-2 rounded-xl bg-[#2DD4BF] px-4 py-2 text-sm font-semibold text-[#0B1020] transition-colors hover:bg-[#5EEAD4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            <CheckCircle2
                              className="h-4 w-4"
                              aria-hidden="true"
                            />
                            <span>
                              {submittingId === activeCandidate.id
                                ? 'Saving...'
                                : 'Confirm'}
                            </span>
                            <kbd className="rounded bg-[#0B1020]/15 px-1.5 py-0.5 font-mono text-[11px] font-bold text-[#0B1020]">
                              A
                            </kbd>
                          </button>

                          <button
                            type="button"
                            onClick={() =>
                              void handleDecision(
                                activeCandidate.id,
                                'reject',
                                noteText,
                              )
                            }
                            disabled={IS_PREVIEW_MODE || submittingId !== null}
                            className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-[#EF4444]/60 bg-[#EF4444]/20 px-4 py-2 text-sm font-semibold text-red-100 transition-colors hover:bg-[#EF4444]/30 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            <XCircle
                              className="h-4 w-4 text-[#FCA5A5]"
                              aria-hidden="true"
                            />
                            <span>
                              {submittingId === activeCandidate.id
                                ? 'Saving...'
                                : 'Reject'}
                            </span>
                            <kbd className="rounded bg-[#0B1020]/60 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-red-100">
                              R
                            </kbd>
                          </button>
                        </div>

                        <button
                          type="button"
                          onClick={() => {
                            if (lastUndoTargetId) {
                              void handleDecision(lastUndoTargetId, 'undo')
                            }
                          }}
                          disabled={IS_PREVIEW_MODE || !lastUndoTargetId || submittingId !== null}
                          className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 py-2 text-sm font-medium text-slate-200 transition-colors hover:border-[#F59E0B]/50 hover:bg-[#F59E0B]/15 hover:text-[#F59E0B] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          <RotateCcw className="h-4 w-4" aria-hidden="true" />
                          <span>Undo</span>
                        </button>
                      </div>
                    </div>
                  </GlassCard>

                  {/* Plain-Language Signals & Confounders */}
                  <GlassCard className="p-5">
                    <h2 className="mb-3 text-sm font-semibold text-slate-100">
                      Evidence signals & handled confounders
                    </h2>
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                          Signals evaluated
                        </h3>
                        {signalsUsed.length === 0 ? (
                          <p className="text-xs text-slate-400">
                            No signal breakdown recorded.
                          </p>
                        ) : (
                          <ul className="space-y-1.5 text-xs text-slate-200">
                            {signalsUsed.map((sig, idx) => (
                              <li
                                key={`${sig}-${idx}`}
                                className="flex items-start gap-2"
                              >
                                <Calendar
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#2DD4BF]"
                                  aria-hidden="true"
                                />
                                <span>{formatSignalPlainLanguage(sig)}</span>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>

                      <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                          Confounders handled
                        </h3>
                        {confoundersSuppressed.length === 0 ? (
                          <p className="text-xs text-slate-400">
                            No significant confounders triggered masking in this sector.
                          </p>
                        ) : (
                          <ul className="space-y-1.5 text-xs text-slate-200">
                            {confoundersSuppressed.map((conf, idx) => (
                              <li
                                key={`${conf}-${idx}`}
                                className="flex items-start gap-2"
                              >
                                <ShieldCheck
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F59E0B]"
                                  aria-hidden="true"
                                />
                                <span>
                                  {formatConfounderPlainLanguage(conf)}
                                </span>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    </div>
                  </GlassCard>
                </motion.div>
              </AnimatePresence>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
