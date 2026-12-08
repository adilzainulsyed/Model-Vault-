import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AppDataProvider } from './context/AppDataContext'
import { AppShell } from './components/layout/AppShell'

const Overview = lazy(() => import('./pages/Overview').then((module) => ({ default: module.Overview })))
const Unlearning = lazy(() => import('./pages/Unlearning').then((module) => ({ default: module.Unlearning })))
const History = lazy(() => import('./pages/History').then((module) => ({ default: module.History })))
const RequestDetail = lazy(() => import('./pages/RequestDetail').then((module) => ({ default: module.RequestDetail })))
const Analytics = lazy(() => import('./pages/Analytics').then((module) => ({ default: module.Analytics })))
const SystemStatus = lazy(() => import('./pages/SystemStatus').then((module) => ({ default: module.SystemStatus })))

function App() {
  return (
    <AppDataProvider>
      <BrowserRouter>
        <Suspense fallback={<div className="page-state route-loading">Loading workspace…</div>}>
          <Routes>
            <Route element={<AppShell />}>
              <Route index element={<Overview />} />
              <Route path="unlearning" element={<Unlearning />} />
              <Route path="history" element={<History />} />
              <Route path="history/:requestId" element={<RequestDetail />} />
              <Route path="analytics" element={<Analytics />} />
              <Route path="system" element={<SystemStatus />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </AppDataProvider>
  )
}

export default App
