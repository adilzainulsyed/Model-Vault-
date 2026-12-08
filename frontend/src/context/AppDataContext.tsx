import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { apiService, getApiErrorMessage } from '../services/api'
import type {
  ApiRoot,
  BenchmarkResponse,
  HealthResponse,
  UnlearningDetailResponse,
  UnlearningRequest,
} from '../types/api'
import { AppDataContext, type AppData } from './appData'

type ConnectionState = AppData['connection']

export function AppDataProvider({ children }: { children: ReactNode }) {
  const [requests, setRequests] = useState<UnlearningRequest[]>([])
  const [historyLoading, setHistoryLoading] = useState(true)
  const [historyError, setHistoryError] = useState<string | null>(null)
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null)
  const [benchmarkLoading, setBenchmarkLoading] = useState(true)
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null)
  const [details, setDetails] = useState<Record<string, UnlearningDetailResponse>>({})
  const [connection, setConnection] = useState<ConnectionState>('checking')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [apiRoot, setApiRoot] = useState<ApiRoot | null>(null)
  const detailPromises = useRef(new Map<string, Promise<UnlearningDetailResponse>>())
  const detailsRef = useRef<Record<string, UnlearningDetailResponse>>({})
  const backendCheck = useRef<Promise<void> | null>(null)

  const loadHistory = useCallback(async (showLoading: boolean) => {
    if (showLoading) {
      setHistoryLoading(true)
      setHistoryError(null)
    }
    try {
      const response = await apiService.getHistory()
      setRequests(response.requests)
      return response.requests
    } catch (error) {
      const message = getApiErrorMessage(error)
      setHistoryError(message)
      throw error
    } finally {
      setHistoryLoading(false)
    }
  }, [])
  const refreshHistory = useCallback(() => loadHistory(true), [loadHistory])

  const loadBenchmark = useCallback(async (showLoading: boolean) => {
    if (showLoading) {
      setBenchmarkLoading(true)
      setBenchmarkError(null)
    }
    try {
      setBenchmark(await apiService.getLatestExperiment())
    } catch (error) {
      setBenchmarkError(getApiErrorMessage(error))
    } finally {
      setBenchmarkLoading(false)
    }
  }, [])
  const refreshBenchmark = useCallback(() => loadBenchmark(true), [loadBenchmark])

  const getRequestDetail = useCallback(async (requestId: string) => {
    const cached = detailsRef.current[requestId]
    if (cached) return cached
    const active = detailPromises.current.get(requestId)
    if (active) return active

    const request = apiService.getRequest(requestId).then((detail) => {
      detailsRef.current[requestId] = detail
      setDetails((current) => ({ ...current, [requestId]: detail }))
      return detail
    }).finally(() => {
      detailPromises.current.delete(requestId)
    })
    detailPromises.current.set(requestId, request)
    return request
  }, [])

  const checkBackend = useCallback(() => {
    if (backendCheck.current) return backendCheck.current
    const request = Promise.all([apiService.getHealth(), apiService.getRoot()])
      .then(([healthResponse, rootResponse]) => {
        setHealth(healthResponse)
        setApiRoot(rootResponse)
        setConnection('connected')
      })
      .catch(() => {
        setHealth(null)
        setApiRoot(null)
        setConnection('disconnected')
      })
      .finally(() => {
        backendCheck.current = null
      })
    backendCheck.current = request
    return request
  }, [])

  useEffect(() => {
    void loadHistory(false).catch(() => undefined)
    void loadBenchmark(false)
    void checkBackend()
  }, [checkBackend, loadBenchmark, loadHistory])

  const value: AppData = {
      requests,
      historyLoading,
      historyError,
      refreshHistory,
      benchmark,
      benchmarkLoading,
      benchmarkError,
      refreshBenchmark,
      details,
      getRequestDetail,
      connection,
      health,
      apiRoot,
      checkBackend,
    }

  return (
    <AppDataContext.Provider value={value}>
      {children}
    </AppDataContext.Provider>
  )
}
