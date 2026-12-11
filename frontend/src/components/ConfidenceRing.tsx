export interface ConfidenceRingProps {
  /** Normalized confidence score from 0 to 100, or null when uncomputed */
  value: number | null
  size?: number
  strokeWidth?: number
  label?: string
  className?: string
}

export function ConfidenceRing({
  value,
  size = 64,
  strokeWidth = 6,
  label = 'Confidence',
  className = '',
}: ConfidenceRingProps) {
  const clamped =
    value === null ? null : Math.max(0, Math.min(100, Math.round(value)))
  const radius = (size - strokeWidth) / 2
  const circumference = 2 * Math.PI * radius
  const dashOffset =
    clamped === null
      ? circumference
      : circumference - (clamped / 100) * circumference

  const strokeColor =
    clamped === null
      ? 'rgba(255, 255, 255, 0.2)'
      : clamped >= 75
        ? '#2DD4BF'
        : clamped >= 45
          ? '#F59E0B'
          : '#EF4444'

  return (
    <div
      className={`inline-flex flex-col items-center gap-2 ${className}`.trim()}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={clamped ?? undefined}
      aria-valuetext={clamped === null ? 'Not computed' : `${clamped}%`}
    >
      <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
        <svg
          width={size}
          height={size}
          viewBox={`0 0 ${size} ${size}`}
          className="-rotate-90"
          aria-hidden="true"
        >
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="rgba(255, 255, 255, 0.1)"
            strokeWidth={strokeWidth}
          />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            className="motion-safe:transition-[stroke-dashoffset,stroke] motion-safe:duration-300"
          />
        </svg>
        <span className="absolute font-mono text-xs font-semibold tabular-nums text-slate-100">
          {clamped === null ? '—' : `${clamped}%`}
        </span>
      </div>
      <span className="text-xs text-slate-400">{label}</span>
    </div>
  )
}
