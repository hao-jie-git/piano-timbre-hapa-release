import type { ApiResponse } from '../types'

export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

export async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, options)
  const payload = (await response.json()) as ApiResponse<T>
  if (!response.ok || !payload.ok) {
    throw new Error(payload.message ?? `请求失败：${response.status}`)
  }
  return payload.data as T
}

export async function postJson<T>(path: string, body: unknown): Promise<T> {
  return requestJson<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}
