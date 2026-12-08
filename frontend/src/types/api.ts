export interface ApiRoot {
  project: string
  description: string
  version?: string
  status: string
}

export interface HealthResponse {
  status: string
  service: string
  database: string
}

export interface UnlearningRequest {
  id: string
  sample_id: number
  status: 'pending' | 'success' | 'failed' | string
  created_at: string
  completed_at: string | null
}

export interface UnlearningHistoryResponse {
  requests: UnlearningRequest[]
}

export interface UnlearnResponse {
  status: string
  sample_id: number
  shard_id: number
  affected_slice: number
  replayed_slices: number
  unlearning_time: number
  checkpoint_version: string
  checkpoint_output: string
}

export interface ExperimentDetail {
  id: number
  request_id: string
  affected_shard: number
  affected_slice: number
  replayed_slices: number
  unlearning_time: number
  full_retraining_time: number | null
  speedup: number | null
}

export interface CheckpointDetail {
  id: number
  request_id: string
  version_name: string
  original_checkpoint_path: string
  updated_checkpoint_path: string
  created_at: string
}

export interface UnlearningDetailResponse {
  request: UnlearningRequest
  experiment: ExperimentDetail | null
  checkpoint_version: CheckpointDetail | null
}

export interface BenchmarkResponse {
  deleted_sample_id?: number
  affected_shard?: number
  affected_slice?: number
  replayed_slices?: number
  selective_unlearning_time?: number
  full_retraining_time?: number
  speedup?: number
  deleted_sample_probability_difference?: number
  unlearned_accuracy?: number
  reference_accuracy?: number
  mean_probability_difference?: number
}
