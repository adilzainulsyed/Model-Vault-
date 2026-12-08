import { createContext, useContext } from 'react'
import type {
  ApiRoot,
  BenchmarkResponse,
  HealthResponse,
  UnlearningDetailResponse,
  UnlearningRequest,
} from '../types/api'

type ConnectionState = 'checking' | 'connected' | 'disconnected'

export interface AppData {
  requests: UnlearningRequest[]
  historyLoading: boolean
  historyError: string | null
  refreshHistory: () => Promise<UnlearningRequest[]>
  benchmark: BenchmarkResponse | null
  benchmarkLoading: boolean
  benchmarkError: string | null
  refreshBenchmark: () => Promise<void>
  details: Record<string, UnlearningDetailResponse>
  getRequestDetail: (requestId: string) => Promise<UnlearningDetailResponse>
  connection: ConnectionState
  health: HealthResponse | null
  apiRoot: ApiRoot | null
  checkBackend: () => Promise<void>
}

export const AppDataContext = createContext<AppData | null>(null)

export function useAppData() {
  const context = useContext(AppDataContext)
  if (!context) throw new Error('useAppData must be used within AppDataProvider')
  return context
}
