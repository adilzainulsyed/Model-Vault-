import axios from 'axios'
import type {
  ApiRoot,
  BenchmarkResponse,
  HealthResponse,
  UnlearnResponse,
  UnlearningDetailResponse,
  UnlearningHistoryResponse,
} from '../types/api'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000',
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
})

export const apiService = {
  getRoot: async () => (await api.get<ApiRoot>('/', { timeout: 5000 })).data,
  getHealth: async () => (await api.get<HealthResponse>('/health', { timeout: 5000 })).data,
  getLatestExperiment: async () =>
    (await api.get<BenchmarkResponse>('/api/v1/experiments/latest')).data,
  getHistory: async () =>
    (await api.get<UnlearningHistoryResponse>('/api/v1/unlearning/history')).data,
  getRequest: async (requestId: string) =>
    (await api.get<UnlearningDetailResponse>(`/api/v1/unlearning/${encodeURIComponent(requestId)}`)).data,
  unlearn: async (sampleId: number) =>
    (await api.post<UnlearnResponse>('/api/v1/unlearn', { sample_id: sampleId })).data,
}

export function getApiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (error.response?.status === 404) return 'The requested record or sample was not found.'
    if (error.response?.status === 409) return 'This sample has already been deleted.'
    if (error.code === 'ECONNABORTED') return 'The request timed out. Please try again.'
    if (!error.response) return 'Cannot reach the ModelVault API. Check that FastAPI is running.'
    return `The API returned an error (${error.response.status}).`
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}
