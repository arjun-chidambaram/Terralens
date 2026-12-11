import { ShieldCheck } from 'lucide-react'
import { EmptyState } from '../components'

export function AuditProvenancePage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Audit &amp; Provenance
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Immutable, append-only SQLite audit_log protected by database triggers against UPDATE and DELETE.
        </p>
      </div>

      <EmptyState
        icon={<ShieldCheck className="h-6 w-6" />}
        badgeLabel="Append-Only Ledger"
        title="No audit events recorded yet"
        description="All ingestion runs, model fallbacks, and analyst review decisions will be written here in append-only order."
      />
    </div>
  )
}
