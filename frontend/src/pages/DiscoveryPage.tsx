import { Compass } from 'lucide-react'
import { EmptyState } from '../components'

export function DiscoveryPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Discovery
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Unsupervised clustering and outlier detection over local tile embeddings.
        </p>
      </div>

      <EmptyState
        icon={<Compass className="h-6 w-6" />}
        badgeLabel="Unsupervised Scan"
        title="No feature clusters computed yet"
        description="Run local embedding extraction to surface emerging land-cover patterns, spectral anomalies, and unlabeled change clusters."
      />
    </div>
  )
}
