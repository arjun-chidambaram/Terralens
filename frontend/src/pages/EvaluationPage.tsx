import { Activity } from 'lucide-react'
import { EmptyState } from '../components'

export function EvaluationPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Evaluation
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Verified offline benchmarks generated solely by scripts/eval.py.
        </p>
      </div>

      <EmptyState
        icon={<Activity className="h-6 w-6" />}
        badgeLabel="No Computed Metrics"
        title="Evaluation report not generated yet"
        description="TerraLens never displays uncomputed metrics. Run make eval after implementing retrieval and change detection pipelines to view measured scores."
      />
    </div>
  )
}
