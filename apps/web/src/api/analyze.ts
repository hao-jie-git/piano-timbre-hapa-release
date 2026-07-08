import { postJson } from './client'
import type { AnalysisResult } from '../types'

export type AnalyzePayload = {
  session_id: string
  model_id: string
  analysis_mode: string
  slice_length?: number
  overlap?: number
  aggregation_method: string
  confidence_threshold?: number
  device: string
}

export function analyzeSingle(payload: AnalyzePayload) {
  return postJson<AnalysisResult>('/api/analyze/single', payload)
}
