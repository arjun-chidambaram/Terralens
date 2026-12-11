import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react'

export type ToastTone = 'teal' | 'amber' | 'red' | 'neutral'

export interface ToastItem {
  id: string
  title: string
  description?: string
  tone?: ToastTone
  durationMs?: number
}

interface ToastContextValue {
  pushToast: (toast: Omit<ToastItem, 'id'>) => string
  dismissToast: (id: string) => void
}

const ToastContext = createContext<ToastContextValue | null>(null)

const TONE_META: Record<
  ToastTone,
  { border: string; iconColor: string; Icon: typeof Info }
> = {
  teal: {
    border: 'border-[#2DD4BF]/35',
    iconColor: 'text-[#2DD4BF]',
    Icon: CheckCircle2,
  },
  amber: {
    border: 'border-[#F59E0B]/35',
    iconColor: 'text-[#F59E0B]',
    Icon: AlertTriangle,
  },
  red: {
    border: 'border-[#EF4444]/35',
    iconColor: 'text-[#EF4444]',
    Icon: XCircle,
  },
  neutral: {
    border: 'border-white/15',
    iconColor: 'text-slate-300',
    Icon: Info,
  },
}

interface ToastCardProps {
  toast: ToastItem
  onDismiss: (id: string, restoreFocus: boolean) => void
  registerRef: (id: string, el: HTMLDivElement | null) => void
}

function ToastCard({ toast, onDismiss, registerRef }: ToastCardProps) {
  const tone = toast.tone ?? 'neutral'
  const { border, iconColor, Icon } = TONE_META[tone]
  const [paused, setPaused] = useState(false)
  const duration = toast.durationMs ?? 5000

  useEffect(() => {
    if (duration <= 0 || paused) return
    const timer = window.setTimeout(() => {
      onDismiss(toast.id, false)
    }, duration)
    return () => window.clearTimeout(timer)
  }, [duration, onDismiss, paused, toast.id])

  return (
    <div
      ref={(el) => registerRef(toast.id, el)}
      tabIndex={-1}
      role="status"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocusCapture={() => setPaused(true)}
      onBlurCapture={() => setPaused(false)}
      className={`pointer-events-auto flex w-full max-w-sm items-start gap-3 rounded-2xl border bg-[#0F172A]/95 p-4 text-slate-100 shadow-2xl backdrop-blur-md motion-safe:transition-opacity motion-safe:duration-200 ${border}`}
    >
      <Icon className={`mt-0.5 h-5 w-5 shrink-0 ${iconColor}`} aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="text-sm font-medium text-slate-100">{toast.title}</p>
        {toast.description && (
          <p className="mt-1 text-xs leading-relaxed text-slate-400">
            {toast.description}
          </p>
        )}
      </div>
      <button
        type="button"
        onClick={() => onDismiss(toast.id, true)}
        aria-label={`Dismiss notification: ${toast.title}`}
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-slate-400 transition-colors hover:bg-white/10 hover:text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
      >
        <X className="h-4 w-4" aria-hidden="true" />
      </button>
    </div>
  )
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const [announcement, setAnnouncement] = useState('')
  const containerRef = useRef<HTMLDivElement | null>(null)
  const itemRefs = useRef<Map<string, HTMLDivElement>>(new Map())
  const toastsRef = useRef<ToastItem[]>([])
  const priorFocusRef = useRef<HTMLElement | null>(null)
  const supportsPopover =
    typeof HTMLElement !== 'undefined' &&
    Object.hasOwn(HTMLElement.prototype, 'popover')

  toastsRef.current = toasts

  const registerRef = useCallback((id: string, el: HTMLDivElement | null) => {
    if (el) {
      itemRefs.current.set(id, el)
    } else {
      itemRefs.current.delete(id)
    }
  }, [])

  const pushToast = useCallback((toast: Omit<ToastItem, 'id'>) => {
    const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
    if (document.activeElement instanceof HTMLElement) {
      priorFocusRef.current = document.activeElement
    }
    setToasts((prev) => [...prev, { ...toast, id }])
    const text = toast.description
      ? `${toast.title}. ${toast.description}`
      : toast.title
    setAnnouncement(text)
    return id
  }, [])

  const dismissToast = useCallback((id: string, restoreFocus = false) => {
    const current = toastsRef.current
    const index = current.findIndex((item) => item.id === id)
    const remaining = current.filter((item) => item.id !== id)
    setToasts((prev) => prev.filter((item) => item.id !== id))
    if (restoreFocus && index !== -1) {
      queueMicrotask(() => {
        const nextToast = remaining[Math.min(index, remaining.length - 1)]
        if (nextToast) {
          itemRefs.current.get(nextToast.id)?.focus()
        } else {
          priorFocusRef.current?.focus()
        }
      })
    }
  }, [])

  useEffect(() => {
    const container = containerRef.current
    if (!container || !supportsPopover) return
    const el = container as HTMLElement & {
      showPopover?: () => void
      hidePopover?: () => void
    }
    if (toasts.length > 0) {
      if (!container.matches(':popover-open')) {
        try {
          el.showPopover?.()
        } catch {
          // Ignore if already open or top-layer unavailable
        }
      }
    } else if (container.matches(':popover-open')) {
      try {
        el.hidePopover?.()
      } catch {
        // Ignore if already hidden
      }
    }
  }, [supportsPopover, toasts.length])

  return (
    <ToastContext.Provider
      value={{
        pushToast,
        dismissToast: (id: string) => dismissToast(id, false),
      }}
    >
      {children}
      <p className="visually-hidden">Screen reader notifications</p>
      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>
      <div
        ref={containerRef}
        role="region"
        aria-label="Notifications"
        {...(supportsPopover ? ({ popover: 'manual' } as Record<string, string>) : {})}
        className="pointer-events-none fixed inset-auto right-4 bottom-4 z-50 m-0 flex w-auto max-w-[calc(100vw-2rem)] flex-col gap-3 border-0 bg-transparent p-0"
      >
        {toasts.map((toast) => (
          <ToastCard
            key={toast.id}
            toast={toast}
            onDismiss={dismissToast}
            registerRef={registerRef}
          />
        ))}
      </div>
    </ToastContext.Provider>
  )
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext)
  if (!ctx) {
    throw new Error('useToast must be used within a ToastProvider')
  }
  return ctx
}
