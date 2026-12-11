import type { ReactNode } from 'react'

export type BadgeTone = 'neutral' | 'teal' | 'amber' | 'red'

export interface BadgeProps {
  children: ReactNode
  tone?: BadgeTone
  icon?: ReactNode
  pulse?: boolean
  className?: string
}

const TONE_STYLES: Record<BadgeTone, string> = {
  neutral: 'border-white/15 bg-white/5 text-slate-200',
  teal: 'border-[#2DD4BF]/35 bg-[#2DD4BF]/12 text-[#2DD4BF]',
  amber: 'border-[#F59E0B]/35 bg-[#F59E0B]/12 text-[#F59E0B]',
  red: 'border-[#EF4444]/35 bg-[#EF4444]/12 text-[#EF4444]',
}

const DOT_STYLES: Record<BadgeTone, string> = {
  neutral: 'bg-slate-400',
  teal: 'bg-[#2DD4BF]',
  amber: 'bg-[#F59E0B]',
  red: 'bg-[#EF4444]',
}

export function Badge({
  children,
  tone = 'neutral',
  icon,
  pulse = false,
  className = '',
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium tracking-wide ${TONE_STYLES[tone]} ${className}`.trim()}
    >
      {pulse && (
        <span className="relative flex h-2 w-2" aria-hidden="true">
          <span
            className={`absolute inline-flex h-full w-full rounded-full opacity-75 motion-safe:animate-ping ${DOT_STYLES[tone]}`}
          />
          <span className={`relative inline-flex h-2 w-2 rounded-full ${DOT_STYLES[tone]}`} />
        </span>
      )}
      {icon && (
        <span className="inline-flex shrink-0 items-center" aria-hidden="true">
          {icon}
        </span>
      )}
      <span>{children}</span>
    </span>
  )
}
