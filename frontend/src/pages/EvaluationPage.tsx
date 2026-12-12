import { useCallback, useEffect, useState } from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  Clock,
  Cpu,
  Database,
  Layers,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchEvaluationReport } from '../api/evaluation'
import {
  Badge,
  EmptyState,
  GlassCard,
  Skeleton,
  StatCard,
} from '../components'
import type { EvaluationReportResponse } from '../types/evaluation'
import { formatEmbedderTier, formatIndexBackend, formatShortDate } from '../utils/changeLabels'

function formatBytes(bytes?: number | null): string {
  if (bytes == null) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function EvaluationPage() {
  const shouldReduceMotion = useReducedMotion()
  const [report, setReport] = useState<EvaluationReportResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [ablationScope, setAblationScope] = useState<'test' | 'all_data'>('test')

  const loadReport = useCallback(async (signal?: AbortSignal) => {
    setLoading(true)
    setErrorMsg(null)
    try {
      const data = await fetchEvaluationReport(signal)
      setReport(data)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return
      setErrorMsg(
        err instanceof Error ? err.message : 'Unable to load evaluation report.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void loadReport(controller.signal)
    return () => controller.abort()
  }, [loadReport])

  if (loading) {
    return (
      <div className="space-y-6" aria-busy="true">
        <Skeleton className="h-10 w-64 rounded-xl" />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-28 rounded-2xl" />
          ))}
        </div>
        <Skeleton className="h-80 rounded-2xl" />
      </div>
    )
  }

  if (errorMsg) {
    return (
      <div className="space-y-6">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Evaluation
        </h1>
        <GlassCard className="border-[#EF4444]/40 bg-[#EF4444]/10 p-5">
          <div role="alert" className="flex items-start gap-3 text-sm text-red-100">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#EF4444]" aria-hidden="true" />
            <div>
              <p className="font-semibold">Failed to load evaluation report</p>
              <p className="mt-1 text-xs text-red-200">{errorMsg}</p>
            </div>
          </div>
        </GlassCard>
      </div>
    )
  }

  if (!report) {
    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Evaluation
            </h1>
            <p className="mt-1 text-sm text-slate-400">
              Verified offline benchmarks read strictly from reports/evaluation.json.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadReport()}
            className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3.5 py-2 text-xs font-medium text-slate-100 hover:border-[#2DD4BF]/40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          >
            <RefreshCw className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
            Check again
          </button>
        </div>

        <EmptyState
          icon={<Activity className="h-6 w-6" />}
          badgeLabel="Run evaluation"
          title="Evaluation report not generated yet"
          description="TerraLens never shows uncomputed metrics. Run .venv\\Scripts\\python.exe scripts/tasks.py eval to generate reports/evaluation.json and reports/evaluation.md."
        />
      </div>
    )
  }

  const testM = report.change_detection.test_split
  const ret = report.retrieval
  const sysM = report.system
  const lat = sysM.latency_ms
  const hw = sysM.hardware

  const testBarsData = [
    {
      metric: `Precision (${testM.tp}/${testM.tp + testM.fp})`,
      value: Number((testM.precision * 100).toFixed(1)),
    },
    {
      metric: `Recall (${testM.tp}/${testM.total_positive_cases})`,
      value: Number((testM.recall * 100).toFixed(1)),
    },
    {
      metric: 'F1 Score',
      value: Number((testM.f1 * 100).toFixed(1)),
    },
    {
      metric: `Type Acc (${testM.type_correct}/${testM.tp})`,
      value: Number((testM.type_accuracy * 100).toFixed(1)),
    },
  ]

  const ablationChartData = report.change_detection.ablation.map((row) => {
    const scopeMetrics = ablationScope === 'test' ? row.test : row.all_data
    return {
      name: row.label.replace('Without ', 'No '),
      Precision: Number((scopeMetrics.precision * 100).toFixed(1)),
      Recall: Number((scopeMetrics.recall * 100).toFixed(1)),
      falseAlarms: scopeMetrics.fp,
      leaked: scopeMetrics.confounders_leaked,
    }
  })

  const latencyChartData = [
    { op: `Text Query (n=${lat.text_query_count})`, p50: lat.text_p50, p95: lat.text_p95 },
    { op: `Image Query (n=${lat.image_query_count})`, p50: lat.image_p50, p95: lat.image_p95 },
    { op: 'Change (Cached)', p50: lat.change_cached_run, p95: lat.change_cached_run },
  ]

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: shouldReduceMotion ? 0 : 0.2 }}
      className="space-y-6"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
              Evaluation
            </h1>
            <Badge tone="amber" icon={<Layers className="h-3.5 w-3.5" />}>
              {report.dataset_label}
            </Badge>
            <Badge tone="teal">
              {formatEmbedderTier(ret.embedder_tier)} • {ret.embedding_dim}d
            </Badge>
          </div>
          <p className="mt-1 text-sm text-slate-300">
            Computed offline by scripts/evaluate.py on {formatShortDate(report.generated_at)} • VAL threshold {report.change_detection.threshold_used}.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadReport()}
          className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3.5 py-2 text-xs font-medium text-slate-100 hover:border-[#2DD4BF]/40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
        >
          <RefreshCw className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
          Reload report
        </button>
      </div>

      {/* Headline Stat Cards with exact counts */}
      <section aria-label="Headline evaluation metrics" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="TEST Precision"
          value={`${(testM.precision * 100).toFixed(0)}% (${testM.tp} of ${testM.tp + testM.fp})`}
          subtext={`Recall ${(testM.recall * 100).toFixed(0)}% (${testM.tp} of ${testM.total_positive_cases}) • F1 ${testM.f1.toFixed(2)}`}
          icon={<Activity className="h-5 w-5" />}
          tone="teal"
        />
        <StatCard
          label="TEST False Alarms"
          value={`${testM.fp} of ${testM.total_negative_cases}`}
          subtext={`Type acc ${testM.type_correct} of ${testM.tp} • Date err ${testM.mean_date_error_days ?? '—'}d`}
          icon={<ShieldAlert className="h-5 w-5" />}
          tone={testM.fp === 0 ? 'teal' : 'amber'}
        />
        <StatCard
          label="Retrieval nDCG@10"
          value={ret.macro_avg.ndcg_at_10.toFixed(3)}
          subtext={`Recall@5 ${ret.macro_avg.recall_at_5.toFixed(3)} • Recall@10 ${ret.macro_avg.recall_at_10.toFixed(3)}`}
          icon={<Database className="h-5 w-5" />}
          tone="teal"
        />
        <StatCard
          label="Indexed Coverage"
          value={`${sysM.indexed_footprint_km2.toFixed(2)} km²`}
          subtext={`${sysM.scene_count} scenes (${sysM.multi_temporal_extent_km2.toFixed(1)} km² total) • ${sysM.tile_count} tiles`}
          icon={<Cpu className="h-5 w-5" />}
          tone="neutral"
        />
      </section>

      {/* Charts Row: TEST Metrics + Query Latencies */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <GlassCard className="p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Change Detection — TEST Split Only
              </h2>
              <p className="text-xs text-slate-400">
                Region-level geo bbox matching at VAL threshold {report.change_detection.threshold_used} ({testM.tp} of {testM.total_positive_cases} matched, {testM.fp} false alarms).
              </p>
            </div>
            <Badge tone="teal">TEST split</Badge>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={testBarsData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.08)" vertical={false} />
                <XAxis dataKey="metric" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    borderColor: 'rgba(255,255,255,0.15)',
                    borderRadius: '12px',
                    color: '#F1F5F9',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="value" name="Score (%)" fill="#2DD4BF" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Query &amp; Cache Latency (p50 / p95 ms)
              </h2>
              <p className="text-xs text-slate-400">
                Measured across {lat.text_query_count} text queries &amp; {lat.image_query_count} image queries. Cold full-archive change run: {(lat.change_first_run / 1000).toFixed(1)}s.
              </p>
            </div>
            <Badge tone="neutral" icon={<Clock className="h-3 w-3" />}>
              CPU only
            </Badge>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latencyChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.08)" vertical={false} />
                <XAxis dataKey="op" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" unit=" ms" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    borderColor: 'rgba(255,255,255,0.15)',
                    borderRadius: '12px',
                    color: '#F1F5F9',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px', color: '#CBD5E1' }} />
                <Bar dataKey="p50" name="p50 (ms)" fill="#2DD4BF" radius={[6, 6, 0, 0]} />
                <Bar dataKey="p95" name="p95 (ms)" fill="#F59E0B" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Ablation Study Chart + Table */}
      <GlassCard className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Suppression Ablation Study
            </h2>
            <p className="text-xs text-slate-400">
              Each step disabled independently using pipeline toggles. Switch between TEST split and ALL data.
            </p>
          </div>
          <div className="inline-flex rounded-xl border border-white/10 bg-white/5 p-1" role="group" aria-label="Ablation evaluation scope">
            <button
              type="button"
              onClick={() => setAblationScope('test')}
              aria-pressed={ablationScope === 'test'}
              className={`rounded-lg px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-[#2DD4BF] ${
                ablationScope === 'test'
                  ? 'bg-[#2DD4BF] text-[#0B1020]'
                  : 'text-slate-300 hover:text-slate-100'
              }`}
            >
              TEST split
            </button>
            <button
              type="button"
              onClick={() => setAblationScope('all_data')}
              aria-pressed={ablationScope === 'all_data'}
              className={`rounded-lg px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-[#2DD4BF] ${
                ablationScope === 'all_data'
                  ? 'bg-[#2DD4BF] text-[#0B1020]'
                  : 'text-slate-300 hover:text-slate-100'
              }`}
            >
              ALL data
            </button>
          </div>
        </div>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={ablationChartData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
              <CartesianGrid stroke="rgba(255,255,255,0.08)" vertical={false} />
              <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} />
              <YAxis stroke="#94a3b8" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0F172A',
                  borderColor: 'rgba(255,255,255,0.15)',
                  borderRadius: '12px',
                  color: '#F1F5F9',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px', color: '#CBD5E1' }} />
              <Bar dataKey="Precision" name="Precision (%)" fill="#2DD4BF" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Recall" name="Recall (%)" fill="#F59E0B" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 text-slate-400">
                <th className="py-2 pr-3 font-medium">Configuration ({ablationScope === 'test' ? 'TEST split' : 'ALL data'})</th>
                <th className="py-2 pr-3 font-medium">Precision</th>
                <th className="py-2 pr-3 font-medium">Recall</th>
                <th className="py-2 pr-3 font-medium">False Alarms</th>
                <th className="py-2 font-medium">Confounders Leaked</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-slate-200">
              {report.change_detection.ablation.map((row) => {
                const m = ablationScope === 'test' ? row.test : row.all_data
                return (
                  <tr key={row.key}>
                    <td className="py-2.5 pr-3 font-medium text-slate-100">{row.label}</td>
                    <td className="py-2.5 pr-3 font-mono">
                      {m.precision.toFixed(3)} ({m.tp}/{m.tp + m.fp})
                    </td>
                    <td className="py-2.5 pr-3 font-mono">
                      {m.recall.toFixed(3)} ({m.tp}/{m.total_positive_cases})
                    </td>
                    <td className="py-2.5 pr-3 font-mono">{m.fp}</td>
                    <td className="py-2.5 font-mono">
                      {m.confounders_leaked}/{m.total_negative_cases}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Retrieval Table + System Info Table */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <GlassCard className="p-5 xl:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-100">
              Retrieval Benchmarks ({ret.query_count} Queries)
            </h2>
            <span className="font-mono text-xs text-slate-300">
              Embedder: {formatEmbedderTier(ret.embedder_tier)}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400">
                  <th className="py-2 pr-3 font-medium">Query</th>
                  <th className="py-2 pr-3 font-medium">R@1</th>
                  <th className="py-2 pr-3 font-medium">R@5</th>
                  <th className="py-2 pr-3 font-medium">R@10</th>
                  <th className="py-2 font-medium">nDCG@10</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-slate-200">
                {ret.per_query.map((q) => (
                  <tr key={q.query}>
                    <td className="py-2.5 pr-3 font-medium text-slate-100">{q.query}</td>
                    <td className="py-2.5 pr-3 font-mono">
                      {q.recall_at_1.toFixed(3)} ({q.hits_at_1}/{q.total_relevant})
                    </td>
                    <td className="py-2.5 pr-3 font-mono">
                      {q.recall_at_5.toFixed(3)} ({q.hits_at_5}/{q.total_relevant})
                    </td>
                    <td className="py-2.5 pr-3 font-mono">
                      {q.recall_at_10.toFixed(3)} ({q.hits_at_10}/{q.total_relevant})
                    </td>
                    <td className="py-2.5 font-mono text-[#2DD4BF]">{q.ndcg_at_10.toFixed(3)}</td>
                  </tr>
                ))}
                <tr className="border-t border-white/15 bg-white/[0.03] font-semibold text-slate-50">
                  <td className="py-2.5 pr-3">Macro Average</td>
                  <td className="py-2.5 pr-3 font-mono">{ret.macro_avg.recall_at_1.toFixed(3)}</td>
                  <td className="py-2.5 pr-3 font-mono">{ret.macro_avg.recall_at_5.toFixed(3)}</td>
                  <td className="py-2.5 pr-3 font-mono">{ret.macro_avg.recall_at_10.toFixed(3)}</td>
                  <td className="py-2.5 font-mono text-[#2DD4BF]">{ret.macro_avg.ndcg_at_10.toFixed(3)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </GlassCard>

        <GlassCard className="p-5 xl:col-span-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-100">
            System &amp; Hardware Specifications
          </h2>
          <dl className="divide-y divide-white/5 text-xs">
            <div className="flex justify-between py-2">
              <dt className="text-slate-400">Indexed area</dt>
              <dd className="font-mono text-slate-100">
                {sysM.indexed_footprint_km2} km² ({sysM.pixel_size_m} m/px)
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-300">Build time &amp; backend</dt>
              <dd className="font-mono text-slate-100">
                {sysM.build_time_seconds ?? '—'} s • {formatIndexBackend(sysM.index_backend)}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-400">Storage footprint</dt>
              <dd className="font-mono text-slate-100">
                {formatBytes(sysM.storage_bytes?.total_archive_and_artifacts_bytes)} (DB {formatBytes(sysM.storage_bytes?.sqlite_db_bytes)})
              </dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-400">CPU</dt>
              <dd className="text-right font-mono text-slate-100">
                {hw.cpu_model} ({hw.physical_cores ?? '—'}P / {hw.logical_cores ?? '—'}L)
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-400">RAM</dt>
              <dd className="font-mono text-slate-100">
                {hw.ram_total_gb != null ? `${hw.ram_total_gb} GB` : '—'}
              </dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-400">OS &amp; Python</dt>
              <dd className="text-right font-mono text-slate-100">
                {hw.os} • {hw.python_version}
              </dd>
            </div>
          </dl>
        </GlassCard>
      </div>

      {/* Honesty Notes */}
      <GlassCard className="border-[#F59E0B]/30 bg-[#F59E0B]/[0.05] p-5">
        <h2 className="mb-2.5 flex items-center gap-2 text-sm font-semibold text-[#F59E0B]">
          <AlertTriangle className="h-4 w-4" aria-hidden="true" />
          <span>Benchmark Scope &amp; Honesty Notes</span>
        </h2>
        <ul className="space-y-1.5 text-xs leading-relaxed text-slate-200">
          {report.honesty_notes.map((note, idx) => (
            <li key={idx} className="flex items-start gap-2">
              <span className="font-mono text-[#F59E0B]">{idx + 1}.</span>
              <span>{note}</span>
            </li>
          ))}
        </ul>
      </GlassCard>
    </motion.div>
  )
}
