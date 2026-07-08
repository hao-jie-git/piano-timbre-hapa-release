import type { VisualizationData } from '../types'
import { SpectrogramChart } from './charts/SpectrogramChart'

export function HarmonicMaskViewer({ data }: { data?: VisualizationData }) {
  return (
    <div className="grid two">
      <div>
        <h3>谐波注意力图</h3>
        <SpectrogramChart data={data?.mask ? { available: true, values: data.mask, description: data.description } : undefined} title="谐波注意力" />
      </div>
      <div>
        <h3>谐波增强频谱</h3>
        <SpectrogramChart data={data?.enhanced ? { available: true, values: data.enhanced, description: data.description } : undefined} title="谐波增强频谱" />
      </div>
    </div>
  )
}
