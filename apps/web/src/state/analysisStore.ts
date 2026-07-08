import type { AnalysisResult, AudioInfo, ProcessingStep } from '../types'

export type AnalysisMode = 'quick' | 'standard' | 'fine'

export type AnalysisState = {
  sessionId: string
  audioInfo?: AudioInfo
  steps: ProcessingStep[]
  result?: AnalysisResult
}

export const defaultAnalysisConfig = {
  analysis_mode: 'standard' as AnalysisMode,
  aggregation_method: 'confidence_weighted',
  confidence_threshold: 0.35,
  device: 'auto',
}
