import { useId } from 'react'
import { Calendar, Cloud } from 'lucide-react'
import type { ChangeSceneItem } from '../types/change'
import { formatShortDate } from '../utils/changeLabels'

interface AcquisitionTimelineProps {
  scenes: ChangeSceneItem[]
  activeIndex: number
  beforeDate?: string | null
  afterDate?: string | null
  onSelectIndex: (index: number) => void
}

export function AcquisitionTimeline({
  scenes,
  activeIndex,
  beforeDate,
  afterDate,
  onSelectIndex,
}: AcquisitionTimelineProps) {
  const scrubberId = useId()

  if (scenes.length === 0) {
    return null
  }

  const clampedIdx = Math.max(0, Math.min(scenes.length - 1, activeIndex))
  const currentScene = scenes[clampedIdx]
  const beforeShort = formatShortDate(beforeDate)
  const afterShort = formatShortDate(afterDate)

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label
          htmlFor={scrubberId}
          className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300"
        >
          <Calendar className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
          <span>Acquisition timeline ({scenes.length} scenes)</span>
        </label>

        {currentScene && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-slate-200">
            <span>{formatShortDate(currentScene.date)}</span>
            <span className="rounded-md border border-white/10 bg-white/5 px-2 py-0.5 text-[11px] text-slate-200">
              {currentScene.sensor ?? 'Unknown sensor'}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 py-0.5 text-[11px] text-slate-300">
              <Cloud className="h-3 w-3" aria-hidden="true" />
              {Math.round(currentScene.cloud_fraction * 100)}% cloud
            </span>
          </div>
        )}
      </div>

      <input
        id={scrubberId}
        type="range"
        min={0}
        max={Math.max(1, scenes.length - 1)}
        step={1}
        disabled={scenes.length <= 1}
        value={clampedIdx}
        style={
          {
            '--attr-min': 0,
            '--attr-max': Math.max(1, scenes.length - 1),
            '--control-value': clampedIdx,
          } as React.CSSProperties
        }
        aria-label="Acquisition timeline scrubber"
        aria-valuemin={0}
        aria-valuemax={Math.max(0, scenes.length - 1)}
        aria-valuenow={clampedIdx}
        aria-valuetext={
          currentScene
            ? `${formatShortDate(currentScene.date)}, ${currentScene.sensor ?? 'Sensor'}, ${Math.round(currentScene.cloud_fraction * 100)}% cloud`
            : undefined
        }
        onChange={(e) => onSelectIndex(Number(e.target.value))}
        className="terralens-slider focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
      />

      <div
        className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8"
        role="group"
        aria-label="Acquisition dates and sensor markers"
      >
        {scenes.map((sc, idx) => {
          const short = formatShortDate(sc.date)
          const isCurrent = idx === clampedIdx
          const isBefore = Boolean(beforeDate && short === beforeShort)
          const isAfter = Boolean(afterDate && short === afterShort)

          return (
            <button
              key={sc.scene_id}
              type="button"
              onClick={() => onSelectIndex(idx)}
              aria-pressed={isCurrent}
              className={`flex flex-col items-start rounded-xl border px-2.5 py-2 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                isCurrent
                  ? 'border-[#2DD4BF]/60 bg-[#2DD4BF]/12 text-slate-50'
                  : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/25 hover:bg-white/[0.06]'
              }`}
            >
              <span className="font-mono text-[11px] font-semibold tabular-nums">
                {short}
              </span>
              <span className="mt-0.5 text-[11px] text-slate-400">
                {sc.sensor ?? 'Sensor'}
              </span>
              <div className="mt-1 flex flex-wrap gap-1">
                {sc.cloud_fraction >= 0.05 && (
                  <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                    {Math.round(sc.cloud_fraction * 100)}% cld
                  </span>
                )}
                {isBefore && (
                  <span className="rounded bg-slate-200/15 px-1.5 py-0.5 text-[10px] font-medium text-slate-100">
                    Before
                  </span>
                )}
                {isAfter && (
                  <span className="rounded bg-[#2DD4BF]/20 px-1.5 py-0.5 text-[10px] font-medium text-[#2DD4BF]">
                    First seen
                  </span>
                )}
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}
