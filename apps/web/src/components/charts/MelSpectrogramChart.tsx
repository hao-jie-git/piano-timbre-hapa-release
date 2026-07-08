import type { VisualizationData } from '../../types'
import { SpectrogramChart } from './SpectrogramChart'

export function MelSpectrogramChart({ data }: { data?: VisualizationData }) {
  return <SpectrogramChart data={data} title="Mel 频谱" />
}
