import { useEffect, useRef, useState, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Activity,
  Compass,
  Eye,
  GitCompare,
  Layers,
  LayoutDashboard,
  ListChecks,
  Menu,
  PlayCircle,
  Search,
  ShieldCheck,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { Badge } from './Badge'
import { Skeleton } from './Skeleton'
import { IS_PREVIEW_MODE, PREVIEW_BANNER_TEXT } from '../config/preview'
import type { SystemInfoResponse } from '../types/system'

export interface NavItem {
  to: string
  label: string
  icon: typeof LayoutDashboard
  description: string
}

export const NAV_ITEMS: NavItem[] = [
  {
    to: '/',
    label: 'Dashboard',
    icon: LayoutDashboard,
    description: 'Archive telemetry & system status',
  },
  {
    to: '/search',
    label: 'Search',
    icon: Search,
    description: 'Semantic & geospatial tile retrieval',
  },
  {
    to: '/change-explorer',
    label: 'Change Explorer',
    icon: GitCompare,
    description: 'Multi-temporal imagery comparison',
  },
  {
    to: '/discovery',
    label: 'Discovery',
    icon: Compass,
    description: 'Unsupervised cluster & anomaly scan',
  },
  {
    to: '/review-queue',
    label: 'Review Queue',
    icon: ListChecks,
    description: 'Analyst triage of change candidates',
  },
  {
    to: '/audit-provenance',
    label: 'Audit & Provenance',
    icon: ShieldCheck,
    description: 'Append-only lineage & decision log',
  },
  {
    to: '/evaluation',
    label: 'Evaluation',
    icon: Activity,
    description: 'Measured benchmark metrics',
  },
]

interface AppShellProps {
  children: ReactNode
  systemInfo: SystemInfoResponse | null
  systemLoading: boolean
  systemError: string | null
  demoOpen?: boolean
  onStartDemo?: () => void
}

function SidebarNav({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav aria-label="Primary" className="flex flex-1 flex-col gap-2 px-3 py-4">
      <ul className="flex flex-col gap-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          return (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.to === '/'}
                onClick={onNavigate}
                className={({ isActive }) =>
                  `group relative flex min-h-11 items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] ${
                    isActive
                      ? 'border border-[#2DD4BF]/30 bg-[#2DD4BF]/12 text-slate-50'
                      : 'border border-transparent text-slate-300 hover:bg-white/5 hover:text-slate-100'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    {isActive && (
                      <span
                        aria-hidden="true"
                        className="absolute left-0 top-2 bottom-2 w-1 rounded-r-full bg-[#2DD4BF]"
                      />
                    )}
                    <Icon
                      className={`h-4 w-4 shrink-0 ${
                        isActive
                          ? 'text-[#2DD4BF]'
                          : 'text-slate-400 group-hover:text-slate-200'
                      }`}
                      aria-hidden="true"
                    />
                    <span className="truncate">{item.label}</span>
                  </>
                )}
              </NavLink>
            </li>
          )
        })}
      </ul>
    </nav>
  )
}

function BrandHeader() {
  return (
    <div className="flex items-center gap-3 border-b border-white/10 px-4 py-4">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#2DD4BF]/30 bg-[#2DD4BF]/15 text-[#2DD4BF]">
        <Layers className="h-5 w-5" aria-hidden="true" />
      </div>
      <div className="min-w-0">
        <span className="block truncate text-sm font-semibold tracking-tight text-slate-100">
          TerraLens
        </span>
        <span className="block truncate font-mono text-[11px] text-slate-400">
          Offline EO Intelligence
        </span>
      </div>
    </div>
  )
}

export function AppShell({
  children,
  systemInfo,
  systemLoading,
  systemError,
  demoOpen = false,
  onStartDemo,
}: AppShellProps) {
  const location = useLocation()
  const prefersReducedMotion = useReducedMotion()
  const drawerRef = useRef<HTMLDialogElement | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)

  const activeNav =
    NAV_ITEMS.find((item) =>
      item.to === '/' ? location.pathname === '/' : location.pathname === item.to,
    ) ?? NAV_ITEMS[0]

  useEffect(() => {
    document.title = `${activeNav.label} | TerraLens`
  }, [activeNav.label])

  const openDrawer = () => {
    const dialog = drawerRef.current
    if (!dialog) return
    if (!dialog.open) {
      dialog.showModal()
      setDrawerOpen(true)
    }
  }

  const closeDrawer = () => {
    const dialog = drawerRef.current
    if (!dialog) return
    if (dialog.open) {
      dialog.close()
      setDrawerOpen(false)
    }
  }

  const renderNetworkBadge = () => {
    if (IS_PREVIEW_MODE) {
      return (
        <span title="Static online snapshot exported from offline TerraLens">
          <Badge tone="amber" icon={<Eye className="h-3.5 w-3.5" />}>
            Preview (static snapshot)
          </Badge>
        </span>
      )
    }
    if (systemLoading && !systemInfo) {
      return <Skeleton className="h-7 w-28 rounded-full" />
    }
    if (systemError || !systemInfo) {
      return (
        <Badge tone="red" icon={<WifiOff className="h-3.5 w-3.5" />}>
          API OFFLINE
        </Badge>
      )
    }
    if (systemInfo.network_status === 'OFFLINE') {
      return (
        <span title={systemInfo.network_check?.detail ?? 'Startup connectivity check confirmed offline'}>
          <Badge tone="teal" icon={<WifiOff className="h-3.5 w-3.5" />}>
            OFFLINE
          </Badge>
        </span>
      )
    }
    return (
      <span title={systemInfo.network_check?.detail ?? 'Startup connectivity probe succeeded; app uses zero runtime network'}>
        <Badge tone="amber" icon={<Wifi className="h-3.5 w-3.5" />} pulse>
          ONLINE
        </Badge>
      </span>
    )
  }

  return (
    <div className="flex min-h-dvh bg-[#0B1020] text-slate-100">
      <a
        href="#main-content"
        className="visually-hidden fixed top-3 left-3 z-50 rounded-xl border border-[#2DD4BF] bg-[#0B1020] px-4 py-2 text-sm font-medium text-[#2DD4BF] shadow-lg"
      >
        Skip to main content
      </a>

      {/* Desktop persistent sidebar */}
      <aside
        aria-label="Workspace sidebar"
        className="hidden w-64 shrink-0 flex-col border-r border-white/10 bg-[#0B1020]/95 lg:flex"
      >
        <BrandHeader />
        <SidebarNav />
        <div className="border-t border-white/10 p-4">
          <div className="rounded-xl border border-white/10 bg-white/5 p-3">
            <p className="text-xs font-medium text-slate-300">Execution Mode</p>
            <p className="mt-1 font-mono text-[11px] text-slate-400">
              {IS_PREVIEW_MODE ? 'Static snapshot • Read-only' : 'CPU-only • Local SQLite'}
            </p>
          </div>
        </div>
      </aside>

      {/* Mobile accessible modal drawer */}
      <dialog
        ref={drawerRef}
        id="mobile-nav-drawer"
        aria-label="Navigation menu"
        onClose={() => setDrawerOpen(false)}
        onClick={(e) => {
          if (e.target === drawerRef.current) {
            closeDrawer()
          }
        }}
        className="m-0 h-dvh max-h-none w-72 max-w-[85vw] border-r border-white/10 bg-[#0B1020] p-0 text-slate-100 backdrop:bg-black/70 lg:hidden"
      >
        <div className="flex h-full flex-col">
          <div className="flex items-center justify-between border-b border-white/10 pr-2">
            <BrandHeader />
            <button
              type="button"
              onClick={closeDrawer}
              aria-label="Close navigation menu"
              className="flex h-10 w-10 items-center justify-center rounded-xl text-slate-300 hover:bg-white/10 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
          <SidebarNav onNavigate={closeDrawer} />
        </div>
      </dialog>

      {/* Main workspace column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between gap-4 border-b border-white/10 bg-[#0B1020]/85 px-4 backdrop-blur-md sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={openDrawer}
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
              aria-controls="mobile-nav-drawer"
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/10 bg-white/5 text-slate-200 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF] lg:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-slate-100">
                {activeNav.label}
              </p>
              <p className="hidden truncate text-xs text-slate-400 sm:block">
                {activeNav.description}
              </p>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2.5 sm:gap-3">
            {onStartDemo && (
              <button
                type="button"
                onClick={onStartDemo}
                aria-expanded={demoOpen}
                className="inline-flex min-h-9 items-center gap-1.5 rounded-xl border border-[#2DD4BF]/50 bg-[#2DD4BF]/12 px-3 py-1.5 text-xs font-semibold text-[#2DD4BF] transition-colors hover:bg-[#2DD4BF]/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2DD4BF]"
              >
                <PlayCircle className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Demo mode</span>
              </button>
            )}
            {systemInfo && (
              <span className="hidden rounded-full border border-white/10 bg-white/5 px-3 py-1 font-mono text-xs text-slate-300 md:inline-flex">
                Python {systemInfo.python_version}
              </span>
            )}
            {renderNetworkBadge()}
          </div>
        </header>

        {IS_PREVIEW_MODE ? (
          <div
            role="region"
            aria-label="Static online preview notice"
            className="border-b border-[#F59E0B]/35 bg-[#F59E0B]/12 px-4 py-2.5 text-xs font-medium text-amber-100 sm:px-6"
          >
            <div className="mx-auto flex max-w-7xl items-center gap-2.5">
              <Eye className="h-4 w-4 shrink-0 text-[#FBBF24]" aria-hidden="true" />
              <span>{PREVIEW_BANNER_TEXT}</span>
            </div>
          </div>
        ) : (
          systemInfo?.hosted_demo && (
            <div
              role="region"
              aria-label="Hosted live demo notice"
              className="border-b border-[#2DD4BF]/35 bg-[#2DD4BF]/10 px-4 py-2.5 text-xs font-medium text-teal-100 sm:px-6"
            >
              <div className="mx-auto flex max-w-7xl items-center gap-2.5">
                <Wifi className="h-4 w-4 shrink-0 text-[#2DD4BF]" aria-hidden="true" />
                <span>Hosted demo on a Synthetic demo archive. The real TerraLens runs fully offline.</span>
              </div>
            </div>
          )
        )}

        <main id="main-content" className="min-w-0 flex-1 p-4 sm:p-6 lg:p-8">
          <AnimatePresence mode="wait">
            <motion.div
              key={location.pathname}
              initial={prefersReducedMotion ? false : { opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={prefersReducedMotion ? undefined : { opacity: 0, y: -8 }}
              transition={{ duration: prefersReducedMotion ? 0 : 0.16, ease: 'easeOut' }}
              className="mx-auto max-w-7xl space-y-6"
            >
              {children}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  )
}
