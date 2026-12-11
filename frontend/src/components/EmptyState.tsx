import type { ReactNode } from 'react'
import { GlassCard } from './GlassCard'
import { Badge } from './Badge'

export interface EmptyStateProps {
  icon: ReactNode
  title: string
  description: string
  badgeLabel?: string
  action?: ReactNode
  className?: string
}

export function EmptyState({
  icon,
  title,
  description,
  badgeLabel,
  action,
  className = '',
}: EmptyStateProps) {
  return (
    <GlassCard
      className={`flex flex-col items-center justify-center px-6 py-12 text-center ${className}`.trim()}
    >
      <div
        className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-[#2DD4BF]/25 bg-[#2DD4BF]/10 text-[#2DD4BF]"
        aria-hidden="true"
      >
        {icon}
      </div>
      {badgeLabel && (
        <div className="mb-3">
          <Badge tone="neutral">{badgeLabel}</Badge>
        </div>
      )}
      <h2 className="text-lg font-semibold text-slate-100">{title}</h2>
      <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-400">
        {description}
      </p>
      {action && <div className="mt-6">{action}</div>}
    </GlassCard>
  )
}
