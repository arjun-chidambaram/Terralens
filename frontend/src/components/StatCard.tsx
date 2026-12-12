import type { ReactNode } from 'react'
import { GlassCard } from './GlassCard'

export type StatTone = 'neutral' | 'teal' | 'amber' | 'red'

export interface StatCardProps {
  label: string
  value: string | number
  subtext?: string
  icon?: ReactNode
  tone?: StatTone
  mono?: boolean
  className?: string
}

const ACCENT_ICON: Record<StatTone, string> = {
  neutral: 'text-slate-300 bg-white/8 border-white/10',
  teal: 'text-[#2DD4BF] bg-[#2DD4BF]/12 border-[#2DD4BF]/25',
  amber: 'text-[#F59E0B] bg-[#F59E0B]/12 border-[#F59E0B]/25',
  red: 'text-[#EF4444] bg-[#EF4444]/12 border-[#EF4444]/25',
}

export function StatCard({
  label,
  value,
  subtext,
  icon,
  tone = 'neutral',
  mono = true,
  className = '',
}: StatCardProps) {
  return (
    <GlassCard className={`p-5 ${className}`.trim()}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-2">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-300">
            {label}
          </p>
          <p
            className={`text-lg font-semibold leading-tight text-slate-50 xl:text-xl ${
              mono ? 'font-mono tabular-nums' : ''
            }`}
          >
            {value}
          </p>
          {subtext && <p className="text-xs leading-snug text-slate-300">{subtext}</p>}
        </div>
        {icon && (
          <div
            className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border ${ACCENT_ICON[tone]}`}
            aria-hidden="true"
          >
            {icon}
          </div>
        )}
      </div>
    </GlassCard>
  )
}
