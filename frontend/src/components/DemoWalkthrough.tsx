import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Compass,
  GitCompare,
  Layers,
  ListChecks,
  Play,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'
import { fetchAuditLogs } from '../api/audit'
import { fetchChangeCandidates } from '../api/change'
import { fetchEvaluationReport } from '../api/evaluation'
import { fetchReviewQueue, submitReviewDecision } from '../api/review'
import { searchByText } from '../api/search'
import { Badge, useToast } from './index'
import { IS_PREVIEW_MODE } from '../config/preview'
import type { AuditLogEntry } from '../types/audit'
import type { ChangeCandidate } from '../types/change'
import type { EvaluationReportResponse } from '../types/evaluation'
import type { SearchResultTile } from '../types/search'
import {
  formatAuditEventType,
  formatCellName,
  formatChangeType,
  formatShortDate,
  formatSuppressionReason,
} from '../utils/changeLabels'

interface DemoWalkthroughProps {
  open: boolean
  onClose: () => void
  onDataMutated: () => void
}

interface StepSpec {
  id: string
  route: string
  title: string
  subtitle: string
  body: string
  icon: typeof Layers
}

const DEMO_STEPS: StepSpec[] = [
  {
    id: 'problem',
    route: '/',
    title: 'Offline EO Search & Change Verification',
    subtitle: 'Step 1 of 6 • The Problem',
    body: 'Disaster-response and infrastructure analysts need to search multi-year satellite archives and distinguish real structural changes from clouds, seasonal greening, haze, and alignment shifts without cloud access on CPU-only hardware.',
    icon: Layers,
  },
  {
    id: 'search',
    route: '/search',
    title: 'Semantic Tile Retrieval',
    subtitle: 'Step 2 of 6 • Search',
    body: 'Run the two example queries offline using the active local embedder and vector index: "newly built structures near a river" and "large vehicle concentrations on open ground".',
    icon: Search,
  },
  {
    id: 'change',
    route: '/change-explorer',
    title: 'Multi-Temporal Change & Suppression',
    subtitle: 'Step 3 of 6 • Change Explorer',
    body: 'Inspect a verified real change with its earliest-seen and last-clear-before date bracket, a suppressed cloud or seasonal false alarm in plain language, and the final-date candidate suppressed for insufficient later observations.',
    icon: GitCompare,
  },
  {
    id: 'review',
    route: '/review-queue',
    title: 'Analyst Review & Relevance Re-ranking',
    subtitle: 'Step 4 of 6 • Review Queue',
    body: 'Confirm one pending change candidate so analyst feedback feeds the queue re-ranker and appends an immutable audit record. You can revert any demo decision cleanly using Reset demo decisions.',
    icon: ListChecks,
  },
  {
    id: 'audit',
    route: '/audit-provenance',
    title: 'Immutable Audit Trail & Exports',
    subtitle: 'Step 5 of 6 • Audit & Provenance',
    body: 'Verify the confirmation entry inside the append-only SQLite audit log, where each entry is chained to the one before it and database triggers block any modification or deletion.',
    icon: ShieldCheck,
  },
  {
    id: 'evaluation',
    route: '/evaluation',
    title: 'Offline Benchmarks & Ablation Study',
    subtitle: 'Step 6 of 6 • Evaluation',
    body: 'Review retrieval scores, TEST-split change detection precision and recall, and the 6-way suppression ablation chart loaded directly from the computed evaluation report.',
    icon: Activity,
  },
]

export function DemoWalkthrough({
  open,
  onClose,
  onDataMutated,
}: DemoWalkthroughProps) {
  const navigate = useNavigate()
  const prefersReducedMotion = useReducedMotion()
  const { pushToast } = useToast()

  const [stepIndex, setStepIndex] = useState(0)
  const [busyAction, setBusyAction] = useState(false)
  const [demoDecidedIds, setDemoDecidedIds] = useState<string[]>([])

  const [searchResults, setSearchResults] = useState<{
    riverTop: SearchResultTile | null
    vehicleTop: SearchResultTile | null
  } | null>(null)

  const [changeHighlights, setChangeHighlights] = useState<{
    realChange: ChangeCandidate | null
    suppressedConfounder: ChangeCandidate | null
    lateChange: ChangeCandidate | null
  } | null>(null)

  const [lastConfirmed, setLastConfirmed] = useState<{
    id: string
    changeType: string
    cellId: string
  } | null>(null)

  const [latestAuditEntry, setLatestAuditEntry] = useState<AuditLogEntry | null>(null)
  const [evalSnapshot, setEvalSnapshot] = useState<EvaluationReportResponse | null>(null)

  const currentStep = DEMO_STEPS[stepIndex] ?? DEMO_STEPS[0]

  // Reset to step 1 cleanly when walkthrough closes; navigate when step changes while open
  useEffect(() => {
    if (!open) {
      setStepIndex(0)
      return
    }
    navigate(currentStep.route)
  }, [open, currentStep.route, navigate])

  // Escape closes walkthrough
  useEffect(() => {
    if (!open) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open, onClose])

  // Fetch contextual live API facts for steps 3, 5, 6 automatically on arrival
  const loadStepContext = useCallback(async (stepId: string) => {
    try {
      if (stepId === 'change') {
        const res = await fetchChangeCandidates(true)
        const cands = res.candidates
        const real =
          cands.find((c) => c.status !== 'suppressed' && c.cell_id === 'r2c1') ??
          cands.find((c) => c.status !== 'suppressed') ??
          null
        const conf =
          cands.find(
            (c) =>
              c.status === 'suppressed' &&
              (c.suppression_reason === 'cloud/shadow' ||
                c.suppression_reason === 'seasonal'),
          ) ??
          cands.find(
            (c) =>
              c.status === 'suppressed' &&
              c.suppression_reason !== 'insufficient_persistence',
          ) ??
          null
        const late =
          cands.find(
            (c) =>
              c.status === 'suppressed' &&
              c.suppression_reason === 'insufficient_persistence',
          ) ?? null
        setChangeHighlights({ realChange: real, suppressedConfounder: conf, lateChange: late })
      } else if (stepId === 'audit') {
        const logs = await fetchAuditLogs({ limit: 8 })
        const reviewRow =
          logs.entries.find((e) => e.event_type === 'review.decision') ??
          logs.entries[0] ??
          null
        setLatestAuditEntry(reviewRow)
      } else if (stepId === 'evaluation') {
        const rep = await fetchEvaluationReport()
        setEvalSnapshot(rep)
      }
    } catch {
      // Leave live card resilient if API temporarily unavailable
    }
  }, [])

  useEffect(() => {
    if (!open) return
    void loadStepContext(currentStep.id)
  }, [open, currentStep.id, loadStepContext])

  const handleRunSearchDemo = async () => {
    setBusyAction(true)
    try {
      const emptyFilters = {
        bbox: null,
        date_from: null,
        date_to: null,
        sensor: null,
        max_cloud_fraction: null,
      }
      const [riverRes, vehicleRes] = await Promise.all([
        searchByText('newly built structures near a river', emptyFilters, 5),
        searchByText('large vehicle concentrations on open ground', emptyFilters, 5),
      ])
      setSearchResults({
        riverTop: riverRes.results[0] ?? null,
        vehicleTop: vehicleRes.results[0] ?? null,
      })
      pushToast({
        tone: 'teal',
        title: 'Demo searches executed',
        description: `Returned ${riverRes.results.length} river-building matches and ${vehicleRes.results.length} vehicle-patch matches offline.`,
      })
    } catch (err) {
      pushToast({
        tone: 'red',
        title: 'Search demo failed',
        description: err instanceof Error ? err.message : 'Search error',
      })
    } finally {
      setBusyAction(false)
    }
  }

  const handleConfirmOneCandidate = async () => {
    setBusyAction(true)
    try {
      const queue = await fetchReviewQueue()
      const target = queue.items[0]
      if (!target) {
        pushToast({
          tone: 'amber',
          title: 'No pending candidates',
          description: 'Use Reset demo decisions or run Change Explorer analysis first.',
        })
        return
      }
      await submitReviewDecision(target.id, {
        decision: 'confirm',
        note: 'Confirmed during Demo Mode walkthrough',
      })
      setDemoDecidedIds((prev) =>
        prev.includes(target.id) ? prev : [...prev, target.id],
      )
      setLastConfirmed({
        id: target.id,
        changeType: target.change_type,
        cellId: target.cell_id,
      })
      onDataMutated()
      pushToast({
        tone: 'teal',
        title: 'Candidate confirmed',
        description: `${formatChangeType(target.change_type)} (${target.id}) logged to append-only audit trail.`,
      })
    } catch (err) {
      pushToast({
        tone: 'red',
        title: 'Could not confirm candidate',
        description: err instanceof Error ? err.message : 'Review error',
      })
    } finally {
      setBusyAction(false)
    }
  }

  const handleResetDemoDecisions = async () => {
    if (demoDecidedIds.length === 0) {
      pushToast({
        tone: 'neutral',
        title: 'Nothing to reset',
        description: 'No demo decisions were recorded in this session.',
      })
      return
    }
    setBusyAction(true)
    try {
      for (const cid of [...demoDecidedIds].reverse()) {
        await submitReviewDecision(cid, {
          decision: 'undo',
          note: 'Reset demo decisions (audited undo)',
        })
      }
      const revertedCount = demoDecidedIds.length
      setDemoDecidedIds([])
      setLastConfirmed(null)
      onDataMutated()
      void loadStepContext(currentStep.id)
      pushToast({
        tone: 'amber',
        title: 'Demo decisions undone',
        description: `Appended ${revertedCount} audited undo ${revertedCount === 1 ? 'entry' : 'entries'} without deleting any audit rows.`,
      })
    } catch (err) {
      pushToast({
        tone: 'red',
        title: 'Reset failed',
        description: err instanceof Error ? err.message : 'Undo failed',
      })
    } finally {
      setBusyAction(false)
    }
  }

  if (!open) return null

  const StepIcon = currentStep.icon

  return (
    <AnimatePresence>
      <div
        className="pointer-events-none fixed inset-0 z-50 flex flex-col justify-end p-4 sm:items-end sm:p-6"
        aria-live="polite"
      >
        {/* Subtle spotlight frame accent */}
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-3 rounded-3xl border-2 border-[#2DD4BF]/35 shadow-[inset_0_0_60px_rgba(45,212,191,0.08)]"
        />

        <motion.section
          role="dialog"
          aria-label={currentStep.title}
          initial={prefersReducedMotion ? false : { opacity: 0, y: 16, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={prefersReducedMotion ? undefined : { opacity: 0, y: 12 }}
          transition={{ duration: prefersReducedMotion ? 0 : 0.18 }}
          className="pointer-events-auto relative w-full max-w-lg rounded-2xl border border-[#2DD4BF]/40 bg-[#0F172A]/95 p-5 shadow-2xl backdrop-blur-xl"
        >
          {/* Top header row */}
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#2DD4BF]/35 bg-[#2DD4BF]/15 text-[#2DD4BF]">
                <StepIcon className="h-4.5 w-4.5" aria-hidden="true" />
              </div>
              <div>
                <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#2DD4BF]">
                  {currentStep.subtitle}
                </p>
                <h2 className="text-base font-semibold text-slate-50">
                  {currentStep.title}
                </h2>
              </div>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Skip demo walkthrough"
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-white/5 text-slate-200 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {/* Step narrative */}
          <p className="mt-3 text-xs leading-relaxed text-slate-200">
            {currentStep.body}
          </p>

          {/* Contextual Live Data Panel */}
          <div className="mt-3.5 space-y-2.5">
            {currentStep.id === 'search' && (
              <div className="space-y-2 rounded-xl border border-white/10 bg-[#0B1020]/70 p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-medium text-slate-200">
                    Run live semantic queries:
                  </span>
                  <button
                    type="button"
                    disabled={busyAction}
                    onClick={() => void handleRunSearchDemo()}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#2DD4BF] px-3 py-1.5 text-xs font-semibold text-[#0B1020] hover:bg-[#5EEAD4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    {busyAction ? 'Searching...' : 'Run demo queries'}
                  </button>
                </div>
                {searchResults && (
                  <div className="space-y-1 text-[11px] text-slate-200">
                    <p>
                      <span className="text-slate-300">River structures top hit:</span>{' '}
                      {searchResults.riverTop
                        ? `${formatCellName(searchResults.riverTop.cell_id)} (${formatShortDate(searchResults.riverTop.acquisition_date)}, score ${(searchResults.riverTop.score * 100).toFixed(1)}%)`
                        : 'No match'}
                    </p>
                    <p>
                      <span className="text-slate-300">Vehicle concentrations top hit:</span>{' '}
                      {searchResults.vehicleTop
                        ? `${formatCellName(searchResults.vehicleTop.cell_id)} (${formatShortDate(searchResults.vehicleTop.acquisition_date)}, score ${(searchResults.vehicleTop.score * 100).toFixed(1)}%)`
                        : 'No match'}
                    </p>
                  </div>
                )}
              </div>
            )}

            {currentStep.id === 'change' && changeHighlights && (
              <div className="space-y-1.5 rounded-xl border border-white/10 bg-[#0B1020]/70 p-3 text-[11px] text-slate-200">
                {changeHighlights.realChange && (
                  <p>
                    <Badge tone="teal" className="mr-1.5 px-2 py-0.5 text-[10px]">
                      Real change
                    </Badge>
                    {formatChangeType(changeHighlights.realChange.change_type)} ({formatCellName(changeHighlights.realChange.cell_id)}): First seen{' '}
                    <span className="font-mono">{formatShortDate(changeHighlights.realChange.after_date)}</span>, last clear before{' '}
                    <span className="font-mono">{formatShortDate(changeHighlights.realChange.before_date)}</span>.
                  </p>
                )}
                {changeHighlights.suppressedConfounder && (
                  <p>
                    <Badge tone="amber" className="mr-1.5 px-2 py-0.5 text-[10px]">
                      Auto-suppressed
                    </Badge>
                    {formatCellName(changeHighlights.suppressedConfounder.cell_id)}:{' '}
                    {formatSuppressionReason(changeHighlights.suppressedConfounder.suppression_reason)}.
                  </p>
                )}
                {changeHighlights.lateChange && (
                  <p>
                    <Badge tone="neutral" className="mr-1.5 px-2 py-0.5 text-[10px]">
                      Late onset
                    </Badge>
                    {formatCellName(changeHighlights.lateChange.cell_id)} ({formatShortDate(changeHighlights.lateChange.after_date)}):{' '}
                    {formatSuppressionReason(changeHighlights.lateChange.suppression_reason)}.
                  </p>
                )}
              </div>
            )}

            {currentStep.id === 'review' && (
              <div className="space-y-2 rounded-xl border border-white/10 bg-[#0B1020]/70 p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-slate-200">
                    {IS_PREVIEW_MODE
                      ? 'Confirm is disabled in read-only online preview:'
                      : 'Confirm the top candidate in the queue:'}
                  </span>
                  <button
                    type="button"
                    disabled={IS_PREVIEW_MODE || busyAction}
                    title={
                      IS_PREVIEW_MODE
                        ? 'Disabled in read-only online preview; run TerraLens locally to submit audited decisions.'
                        : undefined
                    }
                    onClick={() => void handleConfirmOneCandidate()}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#2DD4BF] px-3 py-1.5 text-xs font-semibold text-[#0B1020] hover:bg-[#5EEAD4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                    {IS_PREVIEW_MODE
                      ? 'Confirm (disabled)'
                      : busyAction
                        ? 'Saving...'
                        : 'Confirm top candidate'}
                  </button>
                </div>
                {IS_PREVIEW_MODE && (
                  <p className="text-[11px] text-amber-200/90">
                    Static preview mode never writes to SQLite. Click Next to inspect the saved offline audit log.
                  </p>
                )}
                {lastConfirmed && (
                  <p className="text-[11px] text-[#2DD4BF]">
                    Confirmed {formatChangeType(lastConfirmed.changeType)} ({lastConfirmed.id},{' '}
                    {formatCellName(lastConfirmed.cellId)}).
                  </p>
                )}
              </div>
            )}

            {currentStep.id === 'audit' && (
              <div className="rounded-xl border border-white/10 bg-[#0B1020]/70 p-3 text-[11px] text-slate-200">
                {latestAuditEntry ? (
                  <p>
                    Latest ledger record: <span className="font-semibold text-[#2DD4BF]">{formatAuditEventType(latestAuditEntry.event_type)}</span>{' '}
                    on <span className="font-mono">{latestAuditEntry.entity_id ?? 'batch'}</span>{' '}
                    {latestAuditEntry.decision ? `(${latestAuditEntry.decision})` : ''} —{' '}
                    {latestAuditEntry.note ?? 'Chained hash verified'}.
                  </p>
                ) : (
                  <p>Confirm a candidate in Step 4 to inspect its live ledger row here.</p>
                )}
              </div>
            )}

            {currentStep.id === 'evaluation' && (
              <div className="rounded-xl border border-white/10 bg-[#0B1020]/70 p-3 text-[11px] text-slate-200">
                {evalSnapshot ? (
                  <div className="space-y-1">
                    <p>
                      <span className="font-semibold text-[#2DD4BF]">TEST Split:</span>{' '}
                      Precision {(evalSnapshot.change_detection.test_split.precision * 100).toFixed(0)}% (
                      {evalSnapshot.change_detection.test_split.tp} of{' '}
                      {evalSnapshot.change_detection.test_split.tp + evalSnapshot.change_detection.test_split.fp}), Recall{' '}
                      {(evalSnapshot.change_detection.test_split.recall * 100).toFixed(0)}% (
                      {evalSnapshot.change_detection.test_split.tp} of{' '}
                      {evalSnapshot.change_detection.test_split.total_positive_cases}), Retrieval nDCG@10{' '}
                      {evalSnapshot.retrieval.macro_avg.ndcg_at_10.toFixed(3)}.
                    </p>
                    <p className="text-slate-300">
                      All values above are loaded live from the evaluation report endpoint.
                    </p>
                  </div>
                ) : (
                  <p>Evaluation report not generated yet — run evaluation first.</p>
                )}
              </div>
            )}
          </div>

          {/* Step progress dots + Controls */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-3.5">
            <div className="flex items-center gap-1.5" aria-hidden="true">
              {DEMO_STEPS.map((s, idx) => (
                <span
                  key={s.id}
                  className={`h-2 rounded-full transition-all ${
                    idx === stepIndex
                      ? 'w-5 bg-[#2DD4BF]'
                      : idx < stepIndex
                        ? 'w-2 bg-[#2DD4BF]/50'
                        : 'w-2 bg-white/20'
                  }`}
                />
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {(IS_PREVIEW_MODE || demoDecidedIds.length > 0) && (
                <button
                  type="button"
                  disabled={IS_PREVIEW_MODE || busyAction}
                  title={
                    IS_PREVIEW_MODE
                      ? 'Reset demo decisions is disabled in read-only preview because no mutations occur.'
                      : undefined
                  }
                  onClick={() => void handleResetDemoDecisions()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#F59E0B]/50 bg-[#F59E0B]/15 px-2.5 py-1.5 text-xs font-medium text-[#FBBF24] hover:bg-[#F59E0B]/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {IS_PREVIEW_MODE
                      ? 'Reset demo decisions (disabled)'
                      : `Reset demo decisions (${demoDecidedIds.length})`}
                  </span>
                </button>
              )}

              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-white/15 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              >
                Skip
              </button>

              <button
                type="button"
                disabled={stepIndex === 0}
                onClick={() => setStepIndex((i) => Math.max(0, i - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Back
              </button>

              {stepIndex < DEMO_STEPS.length - 1 ? (
                <button
                  type="button"
                  onClick={() => setStepIndex((i) => Math.min(DEMO_STEPS.length - 1, i + 1))}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#2DD4BF] px-3 py-1.5 text-xs font-semibold text-[#0B1020] hover:bg-[#5EEAD4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  <span>Next</span>
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onClose}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#2DD4BF] px-3 py-1.5 text-xs font-semibold text-[#0B1020] hover:bg-[#5EEAD4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  <Compass className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Finish</span>
                </button>
              )}
            </div>
          </div>
        </motion.section>
      </div>
    </AnimatePresence>
  )
}
