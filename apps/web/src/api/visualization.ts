import { requestJson } from './client'
import type { VisualizationData } from '../types'

export function fetchVisualization(sessionId: string, kind: 'waveform' | 'stft' | 'mel' | 'mfcc' | 'harmonic') {
  return requestJson<VisualizationData>(`/api/visualization/${sessionId}/${kind}`)
}
