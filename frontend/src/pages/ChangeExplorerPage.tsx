import { GitCompare } from 'lucide-react'
import { EmptyState } from '../components'

export function ChangeExplorerPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          Change Explorer
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Multi-temporal raster inspection using local Leaflet CRS.Simple viewports with zero online basemaps.
        </p>
      </div>

      <EmptyState
        icon={<GitCompare className="h-6 w-6" />}
        badgeLabel="CRS.Simple • No Basemap"
        title="No temporal scene pairs loaded"
        description="Select a baseline (T1) and follow-up (T2) GeoTIFF scene pair to inspect pixel deltas, structural change masks, and candidate bounding boxes."
      />
    </div>
  )
}
