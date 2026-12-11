import type { ElementType, ReactNode } from 'react'

export interface GlassCardProps {
  children: ReactNode
  className?: string
  as?: ElementType
  interactive?: boolean
}

export function GlassCard({
  children,
  className = '',
  as: Component = 'div',
  interactive = false,
}: GlassCardProps) {
  const interactiveClasses = interactive
    ? 'transition-colors duration-200 hover:bg-white/[0.07] hover:border-white/20'
    : ''

  return (
    <Component
      className={`rounded-2xl border border-white/10 bg-white/5 backdrop-blur-md ${interactiveClasses} ${className}`.trim()}
    >
      {children}
    </Component>
  )
}
