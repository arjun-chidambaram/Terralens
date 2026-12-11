import { Cpu, Database, HardDrive, Layers, RefreshCw, ShieldAlert } from 'lucide-react'
import {
  Badge,
  ConfidenceRing,
  EmptyState,
  GlassCard,
  Skeleton,
  StatCard,
  useToast,
} from '../components'
import type { SystemInfoResponse } from '../types/system'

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

  const handleRefresh = async () => {
    const latest = await onRefreshSystem()
    if (latest) {
      pushToast({
        title: 'System telemetry refreshed',
        description: `Network status: ${latest.network_status} • SQLite ${
          latest.db_ready ? 'ready' : 'unavailable'
        }`,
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

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
            Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Local runtime telemetry, archive readiness, and SQLite persistence status.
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
          <div className="flex items-center gap-3 text-sm text-red-200">
            <ShieldAlert className="h-5 w-5 shrink-0 text-[#EF4444]" aria-hidden="true" />
            <span>Unable to reach local backend `/system/info`: {systemError}</span>
          </div>
        </GlassCard>
      )}

      <section aria-label="Host telemetry" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {systemLoading && !systemInfo ? (
          Array.from({ length: 4 }).map((_, idx) => (
            <GlassCard key={idx} className="p-6" aria-busy="true">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-3 h-7 w-32" />
              <Skeleton className="mt-3 h-3 w-40" />
            </GlassCard>
          ))
        ) : (
          <>
            <StatCard
              label="Python Runtime"
              value={systemInfo ? `v${systemInfo.python_version}` : '—'}
              subtext={systemInfo ? systemInfo.cpu.architecture : 'Waiting for API'}
              icon={<Cpu className="h-5 w-5" />}
              tone="teal"
            />
            <StatCard
              label="Host Compute"
              value={
                systemInfo
                  ? `${systemInfo.cpu.logical_cores} Cores`
                  : '—'
              }
              subtext={
                systemInfo?.cpu.percent !== null && systemInfo?.cpu.percent !== undefined
                  ? `CPU load ${systemInfo.cpu.percent.toFixed(0)}% • CPU-only`
                  : 'CPU-only execution'
              }
              icon={<Layers className="h-5 w-5" />}
              tone="neutral"
            />
            <StatCard
              label="Host Memory"
              value={
                systemInfo?.ram.available_mb != null
                  ? `${Math.round(systemInfo.ram.available_mb)} MB`
                  : '—'
              }
              subtext={
                systemInfo?.ram.total_mb != null
                  ? `Free of ${Math.round(systemInfo.ram.total_mb)} MB total`
                  : 'RAM telemetry unavailable'
              }
              icon={<HardDrive className="h-5 w-5" />}
              tone="amber"
            />
            <StatCard
              label="Indexed Tiles"
              value={systemInfo ? systemInfo.tile_count : '—'}
              subtext={
                systemInfo
                  ? `${systemInfo.scene_count} scenes • ${systemInfo.active_embedder_tier}`
                  : 'SQLite not initialized'
              }
              icon={<Database className="h-5 w-5" />}
              tone={systemInfo?.db_ready ? 'teal' : 'red'}
            />
          </>
        )}
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <EmptyState
          className="lg:col-span-2"
          icon={<Layers className="h-6 w-6" />}
          badgeLabel="Archive Empty"
          title="No satellite scenes ingested yet"
          description="Ingest GeoTIFF imagery or load the Synthetic demo archive in a later step to populate semantic tile embeddings and multi-temporal change candidates."
        />

        <GlassCard className="flex flex-col justify-between p-6">
          <div>
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-100">
                Verification Readiness
              </h2>
              <Badge tone={systemInfo?.network_status === 'OFFLINE' ? 'teal' : 'amber'}>
                {systemInfo?.network_status ?? 'UNKNOWN'}
              </Badge>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Startup connectivity check runs once with a 2s timeout. Metrics stay unpopulated until computed by the evaluation script.
            </p>
          </div>
          <div className="mt-6 flex items-center justify-around border-t border-white/10 pt-6">
            <ConfidenceRing value={null} label="Retrieval mAP" />
            <ConfidenceRing value={null} label="Change F1" />
          </div>
        </GlassCard>
      </div>
    </div>
  )
}
