import { API_BASE } from './client'

export async function analyzeBatch(files: File[], modelId: string, analysisMode: string) {
  const form = new FormData()
  files.forEach((file) => form.append('files', file))
  form.append('model_id', modelId)
  form.append('analysis_mode', analysisMode)
  const response = await fetch(`${API_BASE}/api/batch/analyze`, { method: 'POST', body: form })
  const payload = await response.json()
  if (!response.ok || !payload.ok) {
    throw new Error(payload.message ?? '批量分析失败')
  }
  return payload.data as { rows: Record<string, unknown>[]; json_export_path: string }
}
