export type ApiResponse<T> = {
  ok: boolean
  data?: T
  error_code?: string
  message?: string
}

export type ModelInfo = {
  model_id: string
  display_name: string
  model_type: string
  checkpoint_path: string
  config_path: string
  input_size: number
  num_classes: number
  recommended: boolean
  usage: string
  note: string
  available: boolean
  unavailable_reason?: string | null
}

export type AudioInfo = {
  session_id: string
  file_name: string
  format: string
  file_size_bytes: number
  sample_rate: number
  original_sample_rate: number
  channels: number
  duration_seconds: number
  peak: number
  rms: number
  clipped: boolean
  low_energy: boolean
  original_path: string
  processed_path: string
}

export type ProcessingStep = {
  name: string
  status: 'success' | 'warning' | 'failed' | 'pending'
  message: string
}

export type UploadResult = {
  session_id: string
  audio_info: AudioInfo
  steps: ProcessingStep[]
  supported_formats: string[]
}

export type TopKItem = {
  class_id: number
  class_name: string
  probability: number
}

export type TimbreScores = {
  bass_score: number
  mid_score: number
  treble_score: number
  avg_score: number
}

export type SlicePrediction = {
  slice_index: number
  start_time: number
  end_time: number
  top1: TopKItem
  top3: TopKItem[]
  used_for_aggregation: boolean
}

export type AnalysisResult = {
  record_id: string
  session_id: string
  model: ModelInfo
  audio_info: AudioInfo
  analysis_config: Record<string, unknown>
  top1: TopKItem
  top3: TopKItem[]
  probabilities: number[]
  prediction_entropy: number
  effective_slice_count: number
  total_slice_count: number
  slice_stability: Record<string, number>
  slices: SlicePrediction[]
  scores: TimbreScores
  zone: {
    zone: string
    zone_label: string
    method: string
    confidence: number
    energy_distribution: Record<string, number>
    note: string
  }
  disclaimer: string
  explanation: string
  elapsed_ms: number
  status: string
}

export type VisualizationData = {
  available: boolean
  description?: string
  time?: number[]
  amplitude?: number[]
  times?: number[]
  frequencies?: number[]
  values?: number[][]
  mask?: number[][]
  enhanced?: number[][]
}

export type HistoryRecord = {
  record_id: string
  analysis_time: string
  file_name: string
  model_id: string
  model_name: string
  predicted_class: string
  confidence: number
  scores: TimbreScores
  status: string
  report_path?: string
  result?: AnalysisResult
}
