import { useId, useRef, useState } from 'react'
import { MoveHorizontal } from 'lucide-react'
import { formatShortDate } from '../utils/changeLabels'

interface BeforeAfterSwipeProps {
  beforeImageUrl: string
  afterImageUrl: string
  maskOverlayUrl: string
  beforeDate: string
  afterDate: string
  showMaskOverlay: boolean
  onToggleMaskOverlay: (next: boolean) => void
}

export function BeforeAfterSwipe({
  beforeImageUrl,
  afterImageUrl,
  maskOverlayUrl,
  beforeDate,
  afterDate,
  showMaskOverlay,
  onToggleMaskOverlay,
}: BeforeAfterSwipeProps) {
  const [splitPct, setSplitPct] = useState(50)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const draggingRef = useRef(false)
  const sliderId = useId()
  const maskToggleId = useId()

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0) return
    const pct = Math.round(
      Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100)),
    )
    setSplitPct(pct)
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-slate-300" aria-hidden="true" />
          <span>Before: {formatShortDate(beforeDate)}</span>
          <span className="text-slate-400" aria-hidden="true">|</span>
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#2DD4BF]" aria-hidden="true" />
          <span>First seen: {formatShortDate(afterDate)}</span>
        </div>

        <label
          htmlFor={maskToggleId}
          className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-white/20 hover:bg-white/10"
        >
          <input
            id={maskToggleId}
            type="checkbox"
            checked={showMaskOverlay}
            onChange={(e) => onToggleMaskOverlay(e.target.checked)}
            className="h-4 w-4 rounded border-white/25 bg-[#0B1020] accent-[#2DD4BF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
          />
          <span>Change mask overlay</span>
        </label>
      </div>

      <div
        ref={containerRef}
        onPointerDown={(e) => {
          draggingRef.current = true
          e.currentTarget.setPointerCapture(e.pointerId)
          updateFromClientX(e.clientX)
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return
          updateFromClientX(e.clientX)
        }}
        onPointerUp={() => {
          draggingRef.current = false
        }}
        onPointerCancel={() => {
          draggingRef.current = false
        }}
        className="relative aspect-square w-full max-w-[440px] cursor-ew-resize select-none overflow-hidden rounded-2xl border border-white/10 bg-[#070B16]"
      >
        <img
          src={afterImageUrl}
          alt={`After imagery acquired ${formatShortDate(afterDate)}`}
          className="h-full w-full object-cover"
          draggable={false}
        />

        <div
          className="pointer-events-none absolute inset-0"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          <img
            src={beforeImageUrl}
            alt={`Before imagery acquired ${formatShortDate(beforeDate)}`}
            className="h-full w-full object-cover"
            draggable={false}
          />
        </div>

        {showMaskOverlay && (
          <img
            src={maskOverlayUrl}
            alt="Detected change pixel mask overlay"
            className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-80 mix-blend-screen"
            draggable={false}
          />
        )}

        {/* Vertical divider handle */}
        <div
          className="pointer-events-none absolute inset-y-0 z-10 w-0.5 bg-[#2DD4BF] shadow-[0_0_12px_rgba(45,212,191,0.85)]"
          style={{ left: `${splitPct}%` }}
          aria-hidden="true"
        >
          <div className="absolute top-1/2 -left-4 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-[#2DD4BF] bg-[#0B1020]/90 text-[#2DD4BF] shadow-lg">
            <MoveHorizontal className="h-4 w-4" />
          </div>
        </div>

        <span className="pointer-events-none absolute top-2.5 left-2.5 rounded-lg bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-100 backdrop-blur">
          Before • {formatShortDate(beforeDate)}
        </span>
        <span className="pointer-events-none absolute top-2.5 right-2.5 rounded-lg bg-[#0B1020]/85 px-2 py-0.5 font-mono text-[11px] font-medium text-[#2DD4BF] backdrop-blur">
          After • {formatShortDate(afterDate)}
        </span>
      </div>

      <div className="max-w-[440px] space-y-1">
        <div className="flex items-center justify-between text-xs text-slate-300">
          <label htmlFor={sliderId} className="font-medium">
            Before / After swipe position
          </label>
          <span className="font-mono tabular-nums text-slate-200">{splitPct}%</span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={0}
          max={100}
          step={1}
          value={splitPct}
          style={
            {
              '--attr-min': 0,
              '--attr-max': 100,
              '--control-value': splitPct,
            } as React.CSSProperties
          }
          aria-label="Before and after comparison swipe position"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={splitPct}
          aria-valuetext={`${splitPct}% before imagery, ${100 - splitPct}% after imagery`}
          onChange={(e) => setSplitPct(Number(e.target.value))}
          className="terralens-slider focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
        />
      </div>
    </div>
  )
}
