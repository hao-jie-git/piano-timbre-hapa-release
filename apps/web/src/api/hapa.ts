import { fetchVisualization } from './visualization'

export function fetchHarmonicView(sessionId: string) {
  return fetchVisualization(sessionId, 'harmonic')
}
