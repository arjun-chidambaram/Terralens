import { useCallback, useEffect, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { fetchSystemInfo } from './api/system'
import { ToastProvider } from './components'
import { AppShell } from './components/AppShell'
import { DemoWalkthrough } from './components/DemoWalkthrough'
import { AuditProvenancePage } from './pages/AuditProvenancePage'
import { ChangeExplorerPage } from './pages/ChangeExplorerPage'
import { DashboardPage } from './pages/DashboardPage'
import { DiscoveryPage } from './pages/DiscoveryPage'
import { EvaluationPage } from './pages/EvaluationPage'
import { ReviewQueuePage } from './pages/ReviewQueuePage'
import { SearchPage } from './pages/SearchPage'
import type { SystemInfoResponse } from './types/system'

function AppRoutes() {
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null)
  const [systemLoading, setSystemLoading] = useState(true)
  const [systemError, setSystemError] = useState<string | null>(null)
  const [demoOpen, setDemoOpen] = useState(false)
  const [refreshNonce, setRefreshNonce] = useState(0)

  const loadSystemInfo = useCallback(
    async (signal?: AbortSignal): Promise<SystemInfoResponse | null> => {
      setSystemLoading(true)
      try {
        const data = await fetchSystemInfo(signal)
        setSystemInfo(data)
        setSystemError(null)
        return data
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return null
        setSystemError(err instanceof Error ? err.message : 'Unknown error')
        return null
      } finally {
        setSystemLoading(false)
      }
    },
    [],
  )

  useEffect(() => {
    const controller = new AbortController()
    void loadSystemInfo(controller.signal)
    return () => controller.abort()
  }, [loadSystemInfo])

  return (
    <>
      <AppShell
        systemInfo={systemInfo}
        systemLoading={systemLoading}
        systemError={systemError}
        demoOpen={demoOpen}
        onStartDemo={() => setDemoOpen(true)}
      >
        <Routes>
          <Route
            path="/"
            element={
              <DashboardPage
                key={`dash-${refreshNonce}`}
                systemInfo={systemInfo}
                systemLoading={systemLoading}
                systemError={systemError}
                onRefreshSystem={() => loadSystemInfo()}
              />
            }
          />
          <Route path="/search" element={<SearchPage />} />
          <Route path="/change-explorer" element={<ChangeExplorerPage key={`chg-${refreshNonce}`} />} />
          <Route path="/discovery" element={<DiscoveryPage />} />
          <Route path="/review-queue" element={<ReviewQueuePage key={`rev-${refreshNonce}`} />} />
          <Route path="/audit-provenance" element={<AuditProvenancePage key={`aud-${refreshNonce}`} />} />
          <Route path="/evaluation" element={<EvaluationPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
      <DemoWalkthrough
        open={demoOpen}
        onClose={() => setDemoOpen(false)}
        onDataMutated={() => setRefreshNonce((n) => n + 1)}
      />
    </>
  )
}

export function App() {
  return (
    <BrowserRouter>
      <ToastProvider>
        <AppRoutes />
      </ToastProvider>
    </BrowserRouter>
  )
}

export default App
