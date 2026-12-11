export interface SkeletonProps {
  className?: string
  width?: string
  height?: string
}

export function Skeleton({
  className = '',
  width,
  height,
}: SkeletonProps) {
  return (
    <div
      aria-hidden="true"
      style={{ width, height }}
      className={`rounded-xl bg-white/10 motion-safe:animate-pulse ${className}`.trim()}
    />
  )
}
