import { API_BASE, requestJson } from './client'
import type { AudioInfo, UploadResult } from '../types'

export async function uploadAudio(file: File): Promise<UploadResult> {
  const form = new FormData()
  form.append('file', file)
  const response = await fetch(`${API_BASE}/api/audio/upload`, { method: 'POST', body: form })
  const payload = await response.json()
  if (!response.ok || !payload.ok) {
    throw new Error(payload.message ?? '上传失败')
  }
  return payload.data as UploadResult
}

export function fetchAudioInfo(sessionId: string) {
  return requestJson<AudioInfo>(`/api/audio/${sessionId}/info`)
}
