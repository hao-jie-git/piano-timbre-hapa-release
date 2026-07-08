import { requestJson } from './client'
import type { ModelInfo } from '../types'

export function fetchModels() {
  return requestJson<{ models: ModelInfo[] }>('/api/models')
}

export function fetchRecommendedModel() {
  return requestJson<{ model: ModelInfo }>('/api/models/recommended')
}
