import { ListChecks } from 'lucide-react'
import { EmptyState } from '../components'

export function ReviewQueuePage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Review Queue
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Human-in-the-loop verification queue backed by the SQLite change_candidates table.
        </p>
      </div>

      <EmptyState
        icon={<ListChecks className="h-6 w-6" />}
        badgeLabel="0 Pending Candidates"
        title="Review queue is empty"
        description="Detected multi-temporal change candidates will appear here for analyst approval, rejection, or escalation with recorded provenance."
      />
    </div>
  )
}
