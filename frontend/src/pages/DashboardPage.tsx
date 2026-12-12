import { useCallback, useEffect, useState } from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  GitCompare,
  Layers,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Upload,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { fetchAuditLogs, fetchAuditProvenance } from '../api/audit'
import { fetchChangeCandidates } from '../api/change'
import { fetchEvaluationReport } from '../api/evaluation'
import { fetchReviewQueue } from '../api/review'
import {
  Badge,
  ConfidenceRing,
  EmptyState,
  GlassCard,
  Skeleton,
  StatCard,
  useToast,
} from '../components'
import { IS_PREVIEW_MODE } from '../config/preview'
import type { AuditLogEntry, AuditProvenanceResponse } from '../types/audit'
import type { EvaluationReportResponse } from '../types/evaluation'
import type { SystemInfoResponse } from '../types/system'
import {
  formatAuditEventType,
  formatEmbedderTier,
  formatIndexBackend,
} from '../utils/changeLabels'

interface DashboardPageProps {
  systemInfo: SystemInfoResponse | null
  systemLoading: boolean
  systemError: string | null
  onRefreshSystem: () => Promise<SystemInfoResponse | null>
}

export function DashboardPage({
  systemInfo,
  systemLoading,
  systemError,
  onRefreshSystem,
}: DashboardPageProps) {
  const { pushToast } = useToast()
  const shouldReduceMotion = useReducedMotion()

  const [loadingExtra, setLoadingExtra] = useState(true)
  const [candSummary, setCandSummary] = useState<{
    reported: number
    suppressed: number
  }>({ reported: 0, suppressed: 0 })
  const [reviewCounts, setReviewCounts] = useState<{
    pending: number
    confirmed: number
    rejected: number
  }>({ pending: 0, confirmed: 0, rejected: 0 })
  const [auditEntries, setAuditEntries] = useState<AuditLogEntry[]>([])
  const [provenance, setProvenance] = useState<AuditProvenanceResponse | null>(null)
  const [evalReport, setEvalReport] = useState<EvaluationReportResponse | null>(null)

  const loadDashboardData = useCallback(async (signal?: AbortSignal) => {
    setLoadingExtra(true)
    try {
      const [candsRes, queueRes, auditRes, provRes, evalRes] = await Promise.all([
        fetchChangeCandidates(true, signal).catch(() => null),
        fetchReviewQueue(signal).catch(() => null),
        fetchAuditLogs({ limit: 8 }, signal).catch(() => null),
        fetchAuditProvenance(signal).catch(() => null),
        fetchEvaluationReport(signal).catch(() => null),
      ])

      if (candsRes) {
        setCandSummary({
          reported: candsRes.reported_count,
          suppressed: candsRes.suppressed_count,
        })
      }
      if (queueRes) {
        setReviewCounts({
          pending: queueRes.count,
          confirmed: queueRes.confirmed_count,
          rejected: queueRes.rejected_count,
        })
      }
      if (auditRes) {
        setAuditEntries(auditRes.entries)
      }
      if (provRes) {
        setProvenance(provRes)
      }
      setEvalReport(evalRes)
    } finally {
      setLoadingExtra(false)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void loadDashboardData(controller.signal)
    return () => controller.abort()
  }, [loadDashboardData])

  const handleRefresh = async () => {
    const [latest] = await Promise.all([
      onRefreshSystem(),
      loadDashboardData(),
    ])
    if (latest) {
      pushToast({
        title: 'Dashboard refreshed',
        description: `Network: ${latest.network_status} • ${latest.tile_count} tiles indexed`,
        tone: 'teal',
      })
    } else {
      pushToast({
        title: 'Telemetry refresh failed',
        description: 'Could not reach local FastAPI /system/info endpoint.',
        tone: 'red',
      })
    }
  }

  const testPrecision = evalReport?.change_detection.test_split.precision
  const testTp = evalReport?.change_detection.test_split.tp
  const testFp = evalReport?.change_detection.test_split.fp
  const precisionValue =
    evalReport && testPrecision !== undefined && testTp !== undefined && testFp !== undefined
      ? `${Math.round(testPrecision * 100)}% (${testTp}/${testTp + testFp})`
      : 'Run eval'

  const retrievalNdcgPct =
    evalReport != null
      ? Math.round(evalReport.retrieval.macro_avg.ndcg_at_10 * 100)
      : null
  const testF1Pct =
    evalReport != null
      ? Math.round(evalReport.change_detection.test_split.f1 * 100)
      : null

  const indexBackend =
    provenance?.vector_index?.backend ?? 'faiss_hnsw'
  const datasetLabel = provenance?.dataset_label ?? 'Synthetic demo archive'

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: shouldReduceMotion ? 0 : 0.2 }}
      className="space-y-6"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Dashboard
            </h1>
            <Badge tone="amber" icon={<Layers className="h-3.5 w-3.5" />}>
              {datasetLabel}
            </Badge>
            <Badge
              tone={
                IS_PREVIEW_MODE
                  ? 'amber'
                  : systemInfo?.network_status === 'OFFLINE'
                    ? 'teal'
                    : 'amber'
              }
              icon={
                IS_PREVIEW_MODE ? (
                  <Eye className="h-3.5 w-3.5" />
                ) : systemInfo?.network_status === 'OFFLINE' ? (
                  <WifiOff className="h-3.5 w-3.5" />
                ) : (
                  <Wifi className="h-3.5 w-3.5" />
                )
              }
            >
              {IS_PREVIEW_MODE
                ? 'Preview (static snapshot)'
                : (systemInfo?.network_status ?? 'OFFLINE')}
            </Badge>
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Offline archive telemetry, model status, verified evaluation summary, and live audit feed.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void handleRefresh()}
          className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 py-2 text-sm font-medium text-slate-100 transition-colors hover:border-[#2DD4BF]/40 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
        >
          <RefreshCw className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
          <span>Refresh Telemetry</span>
        </button>
      </div>

      {systemError && (
        <GlassCard className="border-[#EF4444]/40 bg-[#EF4444]/10 p-4">
          <div role="alert" className="flex items-center gap-3 text-sm text-red-200">
            <ShieldAlert className="h-5 w-5 shrink-0 text-[#EF4444]" aria-hidden="true" />
            <span>Unable to reach local backend `/system/info`: {systemError}</span>
          </div>
        </GlassCard>
      )}

      {/* Key Archive & Evaluation Stat Cards */}
      <section aria-label="Archive and verification metrics" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {(systemLoading && !systemInfo) || loadingExtra ? (
          Array.from({ length: 5 }).map((_, idx) => (
            <GlassCard key={idx} className="p-5" aria-busy="true">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-3 h-7 w-28" />
              <Skeleton className="mt-3 h-3 w-36" />
            </GlassCard>
          ))
        ) : (
          <>
            <StatCard
              label="Indexed Tiles"
              value={systemInfo ? systemInfo.tile_count : '—'}
              subtext={systemInfo ? `${formatIndexBackend(indexBackend)} index` : 'SQLite uninitialized'}
              icon={<Database className="h-5 w-5" />}
              tone="teal"
            />
            <StatCard
              label="Scenes"
              value={systemInfo ? systemInfo.scene_count : '—'}
              subtext={
                evalReport
                  ? `${evalReport.system.indexed_footprint_km2} km² footprint`
                  : 'Local GeoTIFF archive'
              }
              icon={<Layers className="h-5 w-5" />}
              tone="neutral"
            />
            <StatCard
              label="Candidates"
              value={candSummary.reported}
              subtext={`${candSummary.suppressed} auto-suppressed`}
              icon={<GitCompare className="h-5 w-5" />}
              tone="amber"
            />
            <StatCard
              label="Confirmed Count"
              value={reviewCounts.confirmed}
              subtext={`${reviewCounts.pending} pending • ${reviewCounts.rejected} rejected`}
              icon={<CheckCircle2 className="h-5 w-5" />}
              tone="teal"
            />
            <StatCard
              label="Measured Precision"
              value={precisionValue}
              subtext={evalReport ? 'TEST split (from evaluation.json)' : 'Run scripts/tasks.py eval'}
              icon={<Activity className="h-5 w-5" />}
              tone={evalReport ? 'teal' : 'neutral'}
            />
          </>
        )}
      </section>

      {/* Model Status + Audit Activity Feed */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="flex flex-col justify-between p-6 lg:col-span-5">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-100">
                Model &amp; Runtime Status
              </h2>
              <Badge tone="teal" icon={<Cpu className="h-3.5 w-3.5" />}>
                CPU-only
              </Badge>
            </div>

            <dl className="divide-y divide-white/10 text-xs">
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-300">Embedder tier</dt>
                <dd className="font-mono text-slate-100">
                  {formatEmbedderTier(systemInfo?.active_embedder_tier)}
                </dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-300">Index backend</dt>
                <dd className="font-mono text-slate-100">
                  {formatIndexBackend(indexBackend)} ({provenance?.vector_index?.ntotal ?? systemInfo?.tile_count ?? 0} vectors)
                </dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-400">Host hardware</dt>
                <dd className="font-mono text-slate-100">
                  Python {systemInfo?.python_version ?? '—'} • {systemInfo?.cpu.logical_cores ?? '—'} cores
                </dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-400">Available RAM</dt>
                <dd className="font-mono text-slate-100">
                  {systemInfo?.ram.available_mb != null
                    ? `${Math.round(systemInfo.ram.available_mb)} / ${Math.round(systemInfo.ram.total_mb ?? 0)} MB`
                    : '—'}
                </dd>
              </div>
            </dl>
          </div>

          <div className="mt-6 flex items-center justify-around border-t border-white/10 pt-5">
            <ConfidenceRing
              value={retrievalNdcgPct}
              label="Retrieval nDCG@10"
            />
            <ConfidenceRing
              value={testF1Pct}
              label="Change TEST F1"
            />
          </div>

          {IS_PREVIEW_MODE && (
            <div className="mt-5 rounded-xl border border-[#F59E0B]/30 bg-[#F59E0B]/10 p-3 text-xs text-amber-100">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">
                  Archive writes (ingestion, live analysis, review) are disabled in static preview.
                </span>
                <button
                  type="button"
                  disabled
                  title="Scene ingestion requires the local offline TerraLens CLI/backend."
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-slate-300 opacity-60 cursor-not-allowed"
                >
                  <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Ingest imagery (disabled)</span>
                </button>
              </div>
            </div>
          )}
        </GlassCard>

        <GlassCard className="p-6 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Recent Audit Activity Feed
              </h2>
              <p className="text-xs text-slate-400">
                Latest append-only events from SQLite audit_log.
              </p>
            </div>
            <Badge tone="teal" icon={<ShieldCheck className="h-3.5 w-3.5" />}>
              {provenance?.audit_entry_count ?? auditEntries.length} total entries
            </Badge>
          </div>

          {auditEntries.length === 0 ? (
            <EmptyState
              icon={<ShieldCheck className="h-5 w-5" />}
              badgeLabel="No events yet"
              title="No audit activity recorded"
              description="Run change analysis or confirm/reject candidates in the Review Queue to record append-only audit entries."
            />
          ) : (
            <ul className="divide-y divide-white/10" aria-label="Audit activity feed">
              {auditEntries.map((entry) => (
                <li key={entry.id} className="flex flex-wrap items-center justify-between gap-3 py-3 text-xs">
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-medium text-slate-100">
                        {formatAuditEventType(entry.event_type)}
                      </span>
                      {entry.entity_id && (
                        <span className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                          {entry.entity_id}
                        </span>
                      )}
                      {entry.decision && (
                        <Badge
                          tone={
                            entry.decision === 'confirm'
                              ? 'teal'
                              : entry.decision === 'reject'
                                ? 'red'
                                : 'amber'
                          }
                        >
                          {entry.decision}
                        </Badge>
                      )}
                    </div>
                    <p className="truncate text-slate-400">
                      {entry.note
                        ? entry.note
                        : entry.previous_status && entry.new_status
                          ? `${entry.previous_status} → ${entry.new_status}`
                          : `Actor: ${entry.actor}`}
                    </p>
                  </div>
                  <span className="shrink-0 font-mono text-[11px] text-slate-400">
                    {entry.created_at.slice(0, 19).replace('T', ' ')}Z
                  </span>
                </li>
              ))}
            </ul>
          )}
        </GlassCard>
      </div>
    </motion.div>
  )
}
