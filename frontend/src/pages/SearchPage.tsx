import { Search } from 'lucide-react'
import { EmptyState } from '../components'

export function SearchPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Search
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Offline semantic and spectral similarity retrieval across indexed satellite tiles.
        </p>
      </div>

      <EmptyState
        icon={<Search className="h-6 w-6" />}
        badgeLabel="FAISS CPU / NumPy Fallback"
        title="No indexed tile embeddings available"
        description="Once scenes are tiled and embedded locally, query land-cover concepts or reference chips here without any network access."
      />
    </div>
  )
}
