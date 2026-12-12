import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import {
  ArrowRight,
  Check,
  Copy,
  Cpu,
  Database,
  Download,
  FileSpreadsheet,
  Filter,
  Fingerprint,
  Hash,
  Layers,
  Lock,
  Package,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react'
import {
  downloadAuditExport,
  fetchAuditLogs,
  fetchAuditProvenance,
} from '../api/audit'
import {
  Badge,
  EmptyState,
  GlassCard,
  Skeleton,
  StatCard,
  useToast,
  type BadgeTone,
} from '../components'
import type {
  AuditLogEntry,
  AuditLogsResponse,
  AuditProvenanceResponse,
  ExportFormat,
} from '../types/audit'
import {
  formatAuditEventType,
  formatChangeType,
  formatEmbedderTier,
  formatEntityType,
  formatIndexBackend,
  formatShortDate,
  formatSplitName,
} from '../utils/changeLabels'

const DECISION_OPTIONS = [
  { value: '', label: 'All decisions' },
  { value: 'confirm', label: 'confirm' },
  { value: 'reject', label: 'reject' },
  { value: 'undo', label: 'undo' },
] as const

function decisionTone(decision: string | null): BadgeTone {
  switch (decision?.toLowerCase()) {
    case 'confirm':
      return 'teal'
    case 'reject':
      return 'red'
    case 'undo':
      return 'amber'
    default:
      return 'neutral'
  }
}

function formatTimestampTime(raw: string | null | undefined): string {
  if (!raw) return ''
  const match = /[T ](\d{2}:\d{2}:\d{2})/.exec(raw)
  return match ? `${match[1]} UTC` : ''
}

function truncateHash(hash: string | null | undefined, head = 12, tail = 6): string {
  if (!hash) return '—'
  if (hash.length <= head + tail + 1) return hash
  return `${hash.slice(0, head)}…${hash.slice(-tail)}`
}

function formatConfigKey(key: string): string {
  return key.replace(/_/g, ' ')
}

function formatConfigValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'boolean') return value ? 'Enabled' : 'Disabled'
  if (typeof value === 'number') {
    return Number.isInteger(value) ? String(value) : value.toFixed(3)
  }
  if (typeof value === 'string') return value || '—'
  return JSON.stringify(value)
}

function formatStatusLabel(status: string): string {
  return status.replace(/_/g, ' ')
}

function getPayloadChangeType(payload: Record<string, unknown>): string | null {
  const raw = payload?.change_type
  return typeof raw === 'string' && raw.trim() ? raw.trim() : null
}

export function AuditProvenancePage() {
  const { pushToast } = useToast()
  const shouldReduceMotion = useReducedMotion()

  const decisionSelectId = useId()
  const dateFromId = useId()
  const dateToId = useId()
  const candidateSearchId = useId()

  // Filter state
  const [decisionFilter, setDecisionFilter] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [candidateInput, setCandidateInput] = useState('')
  const [debouncedCandidateId, setDebouncedCandidateId] = useState('')

  // Data state
  const [logsData, setLogsData] = useState<AuditLogsResponse | null>(null)
  const [logsLoading, setLogsLoading] = useState(true)
  const [logsError, setLogsError] = useState<string | null>(null)

  const [provenance, setProvenance] = useState<AuditProvenanceResponse | null>(null)
  const [provenanceLoading, setProvenanceLoading] = useState(true)
  const [provenanceError, setProvenanceError] = useState<string | null>(null)

  const [exportingFormat, setExportingFormat] = useState<ExportFormat | null>(null)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const copiedTimerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current)
      }
    }
  }, [])

  // Debounce candidate ID search input for smooth querying
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedCandidateId(candidateInput.trim())
    }, 250)
    return () => window.clearTimeout(timer)
  }, [candidateInput])

  const loadLogs = useCallback(
    async (signal?: AbortSignal) => {
      setLogsLoading(true)
      try {
        const data = await fetchAuditLogs(
          {
            decision: decisionFilter || undefined,
            candidate_id: debouncedCandidateId || undefined,
            date_from: dateFrom || undefined,
            date_to: dateTo || undefined,
            limit: 200,
          },
          signal,
        )
        setLogsData(data)
        setLogsError(null)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setLogsError(
          err instanceof Error ? err.message : 'Unable to load audit log entries.',
        )
      } finally {
        setLogsLoading(false)
      }
    },
    [dateFrom, dateTo, debouncedCandidateId, decisionFilter],
  )

  const loadProvenance = useCallback(async (signal?: AbortSignal) => {
    setProvenanceLoading(true)
    try {
      const data = await fetchAuditProvenance(signal)
      setProvenance(data)
      setProvenanceError(null)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return
      setProvenanceError(
        err instanceof Error ? err.message : 'Unable to load model and dataset provenance.',
      )
    } finally {
      setProvenanceLoading(false)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void loadLogs(controller.signal)
    return () => controller.abort()
  }, [loadLogs])

  useEffect(() => {
    const controller = new AbortController()
    void loadProvenance(controller.signal)
    return () => controller.abort()
  }, [loadProvenance])

  const hasActiveFilters = Boolean(
    decisionFilter || dateFrom || dateTo || candidateInput.trim(),
  )

  const handleResetFilters = () => {
    setDecisionFilter('')
    setDateFrom('')
    setDateTo('')
    setCandidateInput('')
    setDebouncedCandidateId('')
  }

  const handleFilterSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setDebouncedCandidateId(candidateInput.trim())
  }

  const handleRefreshAll = () => {
    void loadLogs()
    void loadProvenance()
  }

  const handleExport = async (format: ExportFormat) => {
    setExportingFormat(format)
    try {
      const result = await downloadAuditExport(format)
      pushToast({
        tone: 'teal',
        title: `${format === 'geojson' ? 'GeoJSON' : 'CSV'} export downloaded`,
        description: `Saved ${result.filename} (${result.bytes.toLocaleString()} bytes).`,
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Export download failed.'
      pushToast({
        tone: 'red',
        title: `${format === 'geojson' ? 'GeoJSON' : 'CSV'} export failed`,
        description: msg,
      })
    } finally {
      setExportingFormat(null)
    }
  }

  const handleCopy = async (key: string, value: string, label: string) => {
    try {
      if (!navigator.clipboard) {
        throw new Error('Clipboard API unavailable')
      }
      await navigator.clipboard.writeText(value)
      setCopiedKey(key)
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current)
      }
      copiedTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1800)
      pushToast({
        tone: 'teal',
        title: `${label} copied`,
        description: truncateHash(value, 16, 8),
      })
    } catch {
      pushToast({
        tone: 'amber',
        title: 'Clipboard unavailable',
        description: 'Copy the digest manually from the field.',
      })
    }
  }

  const datasetLabel =
    provenance?.dataset_label ?? logsData?.dataset_label ?? null
  const isSynthetic =
    provenance?.is_synthetic ??
    (datasetLabel ? datasetLabel.toLowerCase().includes('synthetic') : false)

  const statusEntries = useMemo(
    () =>
      provenance
        ? Object.entries(provenance.candidate_status_counts).sort((a, b) =>
            a[0].localeCompare(b[0]),
          )
        : [],
    [provenance],
  )

  const configEntries = useMemo(
    () =>
      provenance
        ? Object.entries(provenance.change_config).sort((a, b) =>
            a[0].localeCompare(b[0]),
          )
        : [],
    [provenance],
  )

  const libraryEntries = useMemo(
    () =>
      provenance
        ? Object.entries(provenance.library_versions)
        : [],
    [provenance],
  )

  const motionProps = shouldReduceMotion
    ? {}
    : {
        initial: { opacity: 0, y: 8 },
        animate: { opacity: 1, y: 0 },
        transition: { duration: 0.22, ease: 'easeOut' as const },
      }

  return (
    <div className="space-y-6">
      {/* Page Header & Export Actions */}
      <motion.div
        {...motionProps}
        className="flex flex-wrap items-start justify-between gap-4"
      >
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Audit &amp; Provenance
            </h1>
            {datasetLabel ? (
              <Badge
                tone={isSynthetic ? 'amber' : 'neutral'}
                icon={<Layers className="h-3.5 w-3.5" />}
              >
                {datasetLabel}
              </Badge>
            ) : (
              <Skeleton className="h-6 w-40 rounded-full" />
            )}
            <Badge tone="teal" icon={<Lock className="h-3.5 w-3.5" />}>
              Append-only trigger active
            </Badge>
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Hash-chained SQLite audit ledger protected against UPDATE and DELETE, paired with cryptographic scene, embedder, and threshold provenance.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleRefreshAll}
            disabled={logsLoading || provenanceLoading}
            className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3.5 py-2 text-sm font-medium text-slate-100 transition-colors hover:border-white/25 hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          >
            <RefreshCw
              className={`h-4 w-4 text-slate-300 ${
                logsLoading || provenanceLoading ? 'motion-safe:animate-spin' : ''
              }`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </button>

          <button
            type="button"
            onClick={() => void handleExport('geojson')}
            disabled={exportingFormat !== null}
            className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-[#2DD4BF]/40 bg-[#2DD4BF]/12 px-4 py-2 text-sm font-medium text-[#2DD4BF] transition-colors hover:border-[#2DD4BF]/65 hover:bg-[#2DD4BF]/20 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          >
            <Download className="h-4 w-4" aria-hidden="true" />
            <span>
              {exportingFormat === 'geojson' ? 'Exporting GeoJSON…' : 'Export GeoJSON'}
            </span>
          </button>

          <button
            type="button"
            onClick={() => void handleExport('csv')}
            disabled={exportingFormat !== null}
            className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 py-2 text-sm font-medium text-slate-100 transition-colors hover:border-[#2DD4BF]/40 hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          >
            <FileSpreadsheet className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
            <span>{exportingFormat === 'csv' ? 'Exporting CSV…' : 'Export CSV'}</span>
          </button>
        </div>
      </motion.div>

      {/* Error Banners */}
      {(logsError || provenanceError) && (
        <div className="space-y-3">
          {logsError && (
            <GlassCard
              className="border-[#EF4444]/40 bg-[#EF4444]/10 p-4"
              as="section"
            >
              <div
                role="alert"
                className="flex flex-wrap items-center justify-between gap-3 text-sm text-red-200"
              >
                <div className="flex items-center gap-3">
                  <ShieldAlert
                    className="h-5 w-5 shrink-0 text-[#EF4444]"
                    aria-hidden="true"
                  />
                  <span>Failed to load audit logs: {logsError}</span>
                </div>
                <button
                  type="button"
                  onClick={() => void loadLogs()}
                  className="rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/15 px-3 py-1.5 text-xs font-medium text-red-100 transition-colors hover:bg-[#EF4444]/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  Retry logs
                </button>
              </div>
            </GlassCard>
          )}
          {provenanceError && (
            <GlassCard
              className="border-[#EF4444]/40 bg-[#EF4444]/10 p-4"
              as="section"
            >
              <div
                role="alert"
                className="flex flex-wrap items-center justify-between gap-3 text-sm text-red-200"
              >
                <div className="flex items-center gap-3">
                  <ShieldAlert
                    className="h-5 w-5 shrink-0 text-[#EF4444]"
                    aria-hidden="true"
                  />
                  <span>Failed to load provenance snapshot: {provenanceError}</span>
                </div>
                <button
                  type="button"
                  onClick={() => void loadProvenance()}
                  className="rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/15 px-3 py-1.5 text-xs font-medium text-red-100 transition-colors hover:bg-[#EF4444]/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  Retry provenance
                </button>
              </div>
            </GlassCard>
          )}
        </div>
      )}

      {/* Summary Stat Strip */}
      <section
        aria-label="Archive and audit summary"
        className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"
      >
        {provenanceLoading && !provenance ? (
          Array.from({ length: 4 }).map((_, idx) => (
            <GlassCard key={idx} className="p-6" aria-busy="true">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-3 h-7 w-28" />
              <Skeleton className="mt-3 h-3 w-40" />
            </GlassCard>
          ))
        ) : (
          <>
            <StatCard
              label="Ingested Scenes"
              value={provenance ? provenance.scene_count : '—'}
              subtext={
                provenance
                  ? `${provenance.tile_count} indexed tiles • ${provenance.dataset_label}`
                  : 'Waiting for provenance API'
              }
              icon={<Database className="h-5 w-5" />}
              tone="teal"
            />
            <StatCard
              label="Ledger Entries"
              value={provenance ? provenance.audit_entry_count : '—'}
              subtext={
                logsData
                  ? `${logsData.count} shown in current filter view`
                  : 'Append-only SQLite table'
              }
              icon={<ShieldCheck className="h-5 w-5" />}
              tone="neutral"
            />
            <StatCard
              label="Embedder Tier"
              value={provenance ? formatEmbedderTier(provenance.embedder.tier) : '—'}
              subtext={
                provenance
                  ? `${provenance.embedder.model_name} • ${provenance.embedder.dim}d`
                  : 'Waiting for embedder metadata'
              }
              icon={<Cpu className="h-5 w-5" />}
              tone={provenance?.embedder.fallback_active ? 'amber' : 'teal'}
              mono={false}
            />
            <StatCard
              label="Change Threshold"
              value={
                provenance
                  ? provenance.change_threshold.confidence_threshold.toFixed(2)
                  : '—'
              }
              subtext={
                provenance?.change_threshold.split_used
                  ? formatSplitName(provenance.change_threshold.split_used)
                  : 'Active confidence cutoff'
              }
              icon={<SlidersHorizontal className="h-5 w-5" />}
              tone="amber"
            />
          </>
        )}
      </section>

      {/* Section 1: Filterable Append-Only Audit Log Table */}
      <motion.section {...motionProps} aria-label="Append-only audit log">
        <GlassCard className="p-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 className="text-lg font-semibold text-slate-50">
                  Append-Only Audit Log
                </h2>
                <Badge tone="teal" icon={<Lock className="h-3 w-3" />}>
                  SQLite UPDATE/DELETE blocked
                </Badge>
                {logsData && (
                  <Badge tone="neutral">
                    {logsData.count} {logsData.count === 1 ? 'entry' : 'entries'}
                  </Badge>
                )}
              </div>
              <p className="mt-1 text-xs text-slate-300">
                Each entry is chained to the one before it using SHA-256 verification.
              </p>
            </div>
          </div>

          {/* Filter Bar */}
          <form
            onSubmit={handleFilterSubmit}
            className="mt-5 grid grid-cols-1 gap-3 rounded-2xl border border-white/10 bg-[#0B1020]/60 p-4 sm:grid-cols-2 lg:grid-cols-12"
          >
            <div className="lg:col-span-2">
              <label
                htmlFor={decisionSelectId}
                className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-200"
              >
                <Filter className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                <span>Decision</span>
              </label>
              <select
                id={decisionSelectId}
                value={decisionFilter}
                onChange={(e) => setDecisionFilter(e.target.value)}
                className="h-10 w-full rounded-xl border border-white/15 bg-[#0B1020] px-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              >
                {DECISION_OPTIONS.map((opt) => (
                  <option key={opt.value || 'all'} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="lg:col-span-2">
              <label
                htmlFor={dateFromId}
                className="mb-1.5 block text-xs font-medium text-slate-200"
              >
                Date from
              </label>
              <input
                id={dateFromId}
                type="date"
                value={dateFrom}
                onChange={(e) => setDateFrom(e.target.value)}
                className="h-10 w-full rounded-xl border border-white/15 bg-[#0B1020] px-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              />
            </div>

            <div className="lg:col-span-2">
              <label
                htmlFor={dateToId}
                className="mb-1.5 block text-xs font-medium text-slate-200"
              >
                Date to
              </label>
              <input
                id={dateToId}
                type="date"
                value={dateTo}
                onChange={(e) => setDateTo(e.target.value)}
                className="h-10 w-full rounded-xl border border-white/15 bg-[#0B1020] px-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              />
            </div>

            <div className="sm:col-span-2 lg:col-span-4">
              <label
                htmlFor={candidateSearchId}
                className="mb-1.5 block text-xs font-medium text-slate-200"
              >
                Candidate ID search
              </label>
              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400"
                  aria-hidden="true"
                />
                <input
                  id={candidateSearchId}
                  type="search"
                  value={candidateInput}
                  onChange={(e) => setCandidateInput(e.target.value)}
                  placeholder="Exact candidate ID (e.g. cand_001)"
                  className="h-10 w-full rounded-xl border border-white/15 bg-[#0B1020] pr-3 pl-9 font-mono text-sm text-slate-100 placeholder:font-sans placeholder:text-slate-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                />
              </div>
            </div>

            <div className="flex items-end lg:col-span-2">
              <button
                type="button"
                onClick={handleResetFilters}
                disabled={!hasActiveFilters}
                className="inline-flex h-10 w-full items-center justify-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3 text-sm font-medium text-slate-200 transition-colors hover:border-white/25 hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              >
                <RotateCcw className="h-4 w-4" aria-hidden="true" />
                <span>Reset filters</span>
              </button>
            </div>
          </form>

          {/* Table / Skeleton / EmptyState */}
          <div className="mt-5">
            {logsLoading && !logsData ? (
              <div className="space-y-3" aria-busy="true" aria-label="Loading audit log">
                {Array.from({ length: 5 }).map((_, idx) => (
                  <Skeleton key={idx} className="h-14 w-full" />
                ))}
              </div>
            ) : !logsData || logsData.entries.length === 0 ? (
              <EmptyState
                icon={<ShieldCheck className="h-6 w-6" />}
                badgeLabel={hasActiveFilters ? 'No Matching Events' : 'Append-Only Ledger'}
                title={
                  hasActiveFilters
                    ? 'No audit events match your filters'
                    : 'No audit events recorded yet'
                }
                description={
                  hasActiveFilters
                    ? 'Adjust the decision, date range, or candidate ID filter, or reset filters to view the full ledger.'
                    : 'All ingestion runs, model fallbacks, and analyst review decisions will be written here in append-only order.'
                }
                action={
                  hasActiveFilters ? (
                    <button
                      type="button"
                      onClick={handleResetFilters}
                      className="inline-flex min-h-10 items-center gap-2 rounded-xl border border-[#2DD4BF]/40 bg-[#2DD4BF]/12 px-4 py-2 text-sm font-medium text-[#2DD4BF] transition-colors hover:bg-[#2DD4BF]/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                    >
                      <RotateCcw className="h-4 w-4" aria-hidden="true" />
                      <span>Reset filters</span>
                    </button>
                  ) : undefined
                }
              />
            ) : (
              <div className="overflow-x-auto rounded-2xl border border-white/10 bg-[#0B1020]/50">
                <table className="w-full min-w-[920px] border-collapse text-left text-sm">
                  <caption className="visually-hidden">
                    Append-only audit log entries
                  </caption>
                  <thead>
                    <tr className="border-b border-white/10 bg-white/[0.03] text-xs font-semibold uppercase tracking-wider text-slate-300">
                      <th scope="col" className="px-4 py-3.5">
                        Timestamp
                      </th>
                      <th scope="col" className="px-4 py-3.5">
                        Event type
                      </th>
                      <th scope="col" className="px-4 py-3.5">
                        Candidate ID
                      </th>
                      <th scope="col" className="px-4 py-3.5">
                        Decision
                      </th>
                      <th scope="col" className="px-4 py-3.5">
                        Status transition
                      </th>
                      <th scope="col" className="px-4 py-3.5">
                        Analyst note
                      </th>
                      <th scope="col" className="px-4 py-3.5">
                        Entry hash &amp; integrity
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/8">
                    {logsData.entries.map((entry) => (
                      <AuditLogRow
                        key={entry.id}
                        entry={entry}
                        copiedKey={copiedKey}
                        onCopy={handleCopy}
                      />
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </GlassCard>
      </motion.section>

      {/* Section 2: Model & Dataset Provenance */}
      <motion.section
        {...motionProps}
        aria-label="Model and dataset provenance"
        className="space-y-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-3">
              <h2 className="text-xl font-semibold tracking-tight text-slate-50">
                Model &amp; Dataset Provenance
              </h2>
              {provenance && (
                <Badge
                  tone={provenance.is_synthetic ? 'amber' : 'neutral'}
                  icon={<Layers className="h-3.5 w-3.5" />}
                >
                  {provenance.dataset_label}
                </Badge>
              )}
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Cryptographic scene SHA-256 digests, active embedder &amp; vector index metadata, calibrated change threshold, configuration hash, and runtime library versions.
            </p>
          </div>
        </div>

        {provenanceLoading && !provenance ? (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2" aria-busy="true">
            {Array.from({ length: 4 }).map((_, idx) => (
              <GlassCard key={idx} className="p-6">
                <Skeleton className="h-5 w-44" />
                <Skeleton className="mt-4 h-28 w-full" />
              </GlassCard>
            ))}
          </div>
        ) : provenance ? (
          <>
            {/* Embedder / Vector Index & Threshold / Config Hash */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              {/* Embedder Tier & Vector Index Details */}
              <GlassCard className="p-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <Cpu className="h-5 w-5 text-[#2DD4BF]" aria-hidden="true" />
                    <h3 className="text-base font-semibold text-slate-100">
                      Embedder Tier &amp; Vector Index
                    </h3>
                  </div>
                  <Badge
                    tone={provenance.embedder.fallback_active ? 'amber' : 'teal'}
                  >
                    {provenance.embedder.fallback_active
                      ? 'Fallback active'
                      : 'Primary tier active'}
                  </Badge>
                </div>

                <dl className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3.5">
                    <dt className="text-xs font-medium text-slate-400">
                      Embedder tier
                    </dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {formatEmbedderTier(provenance.embedder.tier)}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3.5">
                    <dt className="text-xs font-medium text-slate-400">
                      Model name
                    </dt>
                    <dd className="mt-1 break-all font-mono text-sm font-medium text-slate-100">
                      {provenance.embedder.model_name}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3.5">
                    <dt className="text-xs font-medium text-slate-400">
                      Embedding dimension
                    </dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {provenance.embedder.dim}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3.5">
                    <dt className="text-xs font-medium text-slate-300">
                      Vector index backend
                    </dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {formatIndexBackend(provenance.vector_index.backend)}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3.5">
                    <dt className="text-xs font-medium text-slate-300">
                      Indexed vectors
                    </dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {provenance.vector_index.ntotal !== undefined
                        ? provenance.vector_index.ntotal
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3.5">
                    <dt className="text-xs font-medium text-slate-400">
                      Index embedding dim
                    </dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {provenance.vector_index.embedding_dim !== undefined
                        ? provenance.vector_index.embedding_dim
                        : '—'}
                    </dd>
                  </div>
                </dl>
              </GlassCard>

              {/* Calibrated Change Threshold & Config Hash */}
              <GlassCard className="p-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <Fingerprint
                      className="h-5 w-5 text-[#F59E0B]"
                      aria-hidden="true"
                    />
                    <h3 className="text-base font-semibold text-slate-100">
                      Calibrated Threshold &amp; Config Hash
                    </h3>
                  </div>
                  {provenance.change_threshold.split_used && (
                    <Badge tone="neutral">
                      {formatSplitName(provenance.change_threshold.split_used)}
                    </Badge>
                  )}
                </div>

                {/* Config Hash */}
                <div className="mt-5 rounded-xl border border-white/10 bg-[#0B1020]/70 p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
                      <Hash className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                      <span>Config SHA-256 fingerprint</span>
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        void handleCopy('config-hash', provenance.config_hash, 'Config hash')
                      }
                      aria-label="Copy config SHA-256 hash"
                      className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1 text-xs font-medium text-slate-200 transition-colors hover:border-white/25 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                    >
                      {copiedKey === 'config-hash' ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                          <span>Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Copy</span>
                        </>
                      )}
                    </button>
                  </div>
                  <p className="mt-2 break-all font-mono text-xs text-slate-200">
                    {provenance.config_hash}
                  </p>
                </div>

                <dl className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3">
                    <dt className="text-xs text-slate-400">Confidence cutoff</dt>
                    <dd className="mt-1 font-mono text-sm font-semibold text-[#2DD4BF]">
                      {provenance.change_threshold.confidence_threshold.toFixed(3)}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3">
                    <dt className="text-xs text-slate-400">Target precision</dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {provenance.change_threshold.target_precision != null
                        ? provenance.change_threshold.target_precision.toFixed(2)
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3">
                    <dt className="text-xs text-slate-300">Split used</dt>
                    <dd className="mt-1 font-mono text-sm font-medium text-slate-100">
                      {formatSplitName(provenance.change_threshold.split_used)}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0B1020]/60 p-3">
                    <dt className="text-xs text-slate-400">Calibrated at</dt>
                    <dd
                      className="mt-1 font-mono text-sm font-medium text-slate-100"
                      title={provenance.change_threshold.calibrated_at ?? undefined}
                    >
                      {formatShortDate(provenance.change_threshold.calibrated_at)}
                    </dd>
                  </div>
                </dl>

                {/* Candidate Status Counts & Change Config */}
                {statusEntries.length > 0 && (
                  <div className="mt-4">
                    <p className="mb-2 text-xs font-medium text-slate-400">
                      Candidate status distribution
                    </p>
                    <div className="flex flex-wrap gap-2">
                      {statusEntries.map(([status, count]) => (
                        <Badge
                          key={status}
                          tone={
                            status === 'confirmed'
                              ? 'teal'
                              : status === 'rejected'
                                ? 'red'
                                : status === 'suppressed'
                                  ? 'amber'
                                  : 'neutral'
                          }
                        >
                          {formatStatusLabel(status)}: {count}
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}

                {configEntries.length > 0 && (
                  <div className="mt-4">
                    <p className="mb-2 text-xs font-medium text-slate-400">
                      Active pipeline parameters
                    </p>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {configEntries.map(([key, value]) => (
                        <div
                          key={key}
                          className="flex items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.02] px-3 py-1.5 text-xs"
                        >
                          <span className="capitalize text-slate-300">
                            {formatConfigKey(key)}
                          </span>
                          <span className="font-mono text-slate-100">
                            {formatConfigValue(value)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </GlassCard>
            </div>

            {/* Scene SHA-256 Table */}
            <GlassCard className="p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2.5">
                    <h3 className="text-base font-semibold text-slate-100">
                      Scene SHA-256 Registry
                    </h3>
                    <Badge tone={provenance.is_synthetic ? 'amber' : 'neutral'}>
                      {provenance.dataset_label}
                    </Badge>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    Per-scene content digests computed during offline archive ingestion.
                  </p>
                </div>
                <Badge tone="neutral">
                  {provenance.scenes.length}{' '}
                  {provenance.scenes.length === 1 ? 'scene' : 'scenes'}
                </Badge>
              </div>

              <div className="mt-4">
                {provenance.scenes.length === 0 ? (
                  <EmptyState
                    icon={<Database className="h-6 w-6" />}
                    badgeLabel={provenance.dataset_label}
                    title="No scenes ingested yet"
                    description="Ingest GeoTIFF scenes or load the Synthetic demo archive to record scene SHA-256 checksums."
                  />
                ) : (
                  <div className="overflow-x-auto rounded-2xl border border-white/10 bg-[#0B1020]/50">
                    <table className="w-full min-w-[680px] border-collapse text-left text-sm">
                      <caption className="visually-hidden">
                        Ingested scenes with SHA-256 digests
                      </caption>
                      <thead>
                        <tr className="border-b border-white/10 bg-white/[0.03] text-xs font-semibold uppercase tracking-wider text-slate-300">
                          <th scope="col" className="px-4 py-3">
                            Scene ID
                          </th>
                          <th scope="col" className="px-4 py-3">
                            Sensor
                          </th>
                          <th scope="col" className="px-4 py-3">
                            Captured date
                          </th>
                          <th scope="col" className="px-4 py-3">
                            SHA-256 digest
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/8">
                        {provenance.scenes.map((scene) => {
                          const key = `scene-${scene.scene_id}`
                          return (
                            <tr
                              key={scene.scene_id}
                              className="transition-colors hover:bg-white/[0.03]"
                            >
                              <td className="px-4 py-3 font-mono text-xs font-medium text-slate-100">
                                {scene.scene_id}
                              </td>
                              <td className="px-4 py-3 text-slate-200">
                                {scene.sensor ?? '—'}
                              </td>
                              <td
                                className="px-4 py-3 font-mono text-xs text-slate-300"
                                title={scene.captured_at}
                              >
                                {formatShortDate(scene.captured_at)}
                              </td>
                              <td className="px-4 py-3">
                                {scene.sha256 ? (
                                  <div className="flex items-center gap-2">
                                    <code
                                      className="font-mono text-xs text-slate-200"
                                      title={scene.sha256}
                                    >
                                      {scene.sha256}
                                    </code>
                                    <button
                                      type="button"
                                      onClick={() =>
                                        void handleCopy(
                                          key,
                                          scene.sha256,
                                          `SHA-256 for ${scene.scene_id}`,
                                        )
                                      }
                                      aria-label={`Copy SHA-256 for scene ${scene.scene_id}`}
                                      className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-300 transition-colors hover:border-white/25 hover:text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                                    >
                                      {copiedKey === key ? (
                                        <Check
                                          className="h-3.5 w-3.5 text-[#2DD4BF]"
                                          aria-hidden="true"
                                        />
                                      ) : (
                                        <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                                      )}
                                    </button>
                                  </div>
                                ) : (
                                  <span className="text-slate-400">—</span>
                                )}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </GlassCard>

            {/* Runtime Library Versions Table */}
            <GlassCard className="p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <Package className="h-5 w-5 text-[#2DD4BF]" aria-hidden="true" />
                  <div>
                    <h3 className="text-base font-semibold text-slate-100">
                      Runtime Library Versions
                    </h3>
                    <p className="text-xs text-slate-400">
                      Exact Python and scientific package versions queried from the active backend environment.
                    </p>
                  </div>
                </div>
                <Badge tone="neutral">{libraryEntries.length} packages</Badge>
              </div>

              <div className="mt-4 overflow-x-auto rounded-2xl border border-white/10 bg-[#0B1020]/50">
                <table className="w-full border-collapse text-left text-sm">
                  <caption className="visually-hidden">
                    Backend runtime library versions
                  </caption>
                  <thead>
                    <tr className="border-b border-white/10 bg-white/[0.03] text-xs font-semibold uppercase tracking-wider text-slate-300">
                      <th scope="col" className="px-4 py-3">
                        Package / Runtime
                      </th>
                      <th scope="col" className="px-4 py-3">
                        Installed version
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/8">
                    {libraryEntries.map(([name, version]) => {
                      const notInstalled = version === 'not_installed'
                      return (
                        <tr
                          key={name}
                          className="transition-colors hover:bg-white/[0.03]"
                        >
                          <td className="px-4 py-2.5 text-xs font-medium text-slate-200">
                            {name.replace(/_/g, '-')}
                          </td>
                          <td className="px-4 py-2.5">
                            {notInstalled ? (
                              <Badge tone="neutral">Not installed</Badge>
                            ) : (
                              <span className="font-mono text-xs text-[#2DD4BF]">
                                {version}
                              </span>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </GlassCard>
          </>
        ) : null}
      </motion.section>
    </div>
  )
}

interface AuditLogRowProps {
  entry: AuditLogEntry
  copiedKey: string | null
  onCopy: (key: string, value: string, label: string) => Promise<void>
}

function AuditLogRow({ entry, copiedKey, onCopy }: AuditLogRowProps) {
  const timePart = formatTimestampTime(entry.created_at)
  const payloadChangeType = getPayloadChangeType(entry.payload)
  const copyKey = `entry-${entry.id}`

  return (
    <tr className="align-top transition-colors hover:bg-white/[0.03]">
      <td className="px-4 py-3.5 whitespace-nowrap">
        <div
          className="font-mono text-xs font-medium text-slate-100"
          title={entry.created_at}
        >
          {formatShortDate(entry.created_at)}
        </div>
        {timePart && (
          <div className="mt-0.5 font-mono text-[11px] text-slate-400">
            {timePart}
          </div>
        )}
      </td>

      <td className="px-4 py-3.5">
        <div className="text-xs font-medium text-slate-100">
          {formatAuditEventType(entry.event_type)}
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-slate-300">
          <span>Actor: {entry.actor}</span>
          {payloadChangeType && (
            <Badge tone="neutral" className="px-2 py-0.5 text-[11px]">
              {formatChangeType(payloadChangeType)}
            </Badge>
          )}
        </div>
      </td>

      <td className="px-4 py-3.5">
        {entry.entity_id ? (
          <div>
            <span className="font-mono text-xs font-medium text-slate-100">
              {entry.entity_id}
            </span>
            {entry.entity_type && (
              <div className="mt-0.5 text-[11px] text-slate-300">
                {formatEntityType(entry.entity_type)}
              </div>
            )}
          </div>
        ) : (
          <span className="text-slate-300">—</span>
        )}
      </td>

      <td className="px-4 py-3.5">
        {entry.decision ? (
          <Badge tone={decisionTone(entry.decision)}>{entry.decision}</Badge>
        ) : (
          <span className="text-slate-400">—</span>
        )}
      </td>

      <td className="px-4 py-3.5 whitespace-nowrap">
        {entry.previous_status || entry.new_status ? (
          <div className="inline-flex items-center gap-1.5 font-mono text-xs text-slate-200">
            <span className="rounded bg-white/8 px-1.5 py-0.5 text-slate-300">
              {entry.previous_status ?? '—'}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
            <span className="rounded bg-[#2DD4BF]/12 px-1.5 py-0.5 text-[#2DD4BF]">
              {entry.new_status ?? '—'}
            </span>
          </div>
        ) : (
          <span className="text-slate-400">—</span>
        )}
      </td>

      <td className="max-w-xs px-4 py-3.5">
        {entry.note ? (
          <p className="text-xs leading-relaxed text-slate-200">{entry.note}</p>
        ) : (
          <span className="text-slate-400">—</span>
        )}
      </td>

      <td className="px-4 py-3.5">
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-1.5">
            {entry.entry_hash ? (
              <>
                <code
                  className="font-mono text-xs text-slate-200"
                  title={`Entry hash: ${entry.entry_hash}\nPrevious entry hash: ${entry.prev_hash ?? '—'}`}
                >
                  {truncateHash(entry.entry_hash, 12, 6)}
                </code>
                <button
                  type="button"
                  onClick={() =>
                    void onCopy(
                      copyKey,
                      entry.entry_hash ?? '',
                      `Entry hash #${entry.id}`,
                    )
                  }
                  aria-label={`Copy entry hash for audit log #${entry.id}`}
                  className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-white/10 bg-white/5 text-slate-300 transition-colors hover:border-white/25 hover:text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
                >
                  {copiedKey === copyKey ? (
                    <Check
                      className="h-3 w-3 text-[#2DD4BF]"
                      aria-hidden="true"
                    />
                  ) : (
                    <Copy className="h-3 w-3" aria-hidden="true" />
                  )}
                </button>
              </>
            ) : (
              <span className="font-mono text-xs text-slate-400">—</span>
            )}
          </div>
          <Badge
            tone="teal"
            icon={<Lock className="h-3 w-3" />}
            className="w-fit px-2 py-0.5 text-[11px]"
          >
            Append-only trigger
          </Badge>
        </div>
      </td>
    </tr>
  )
}
