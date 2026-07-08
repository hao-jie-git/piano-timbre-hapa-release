import { API_BASE, requestJson } from './client'
import type { HistoryRecord } from '../types'

export function fetchHistory() {
  return requestJson<{ records: HistoryRecord[] }>('/api/history')
}

export function generateReport(recordId: string) {
  return requestJson<{ report_path: string; format: string; pdf_available: boolean }>(
    `/api/reports/${recordId}/generate`,
    { method: 'POST' },
  )
}

export function reportDownloadUrl(recordId: string) {
  return `${API_BASE}/api/reports/${recordId}/download`
}
