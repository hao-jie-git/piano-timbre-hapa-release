import type { VisualizationData } from '../../types'
import { SpectrogramChart } from './SpectrogramChart'

export function MfccHeatmap({ data }: { data?: VisualizationData }) {
  return <SpectrogramChart data={data} title="MFCC 热力图" />
}
