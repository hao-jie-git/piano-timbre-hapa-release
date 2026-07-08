import type { VisualizationData } from '../../types'

export function WaveformChart({ data }: { data?: VisualizationData }) {
  if (!data?.amplitude?.length) return <p className="muted">暂无波形数据。</p>
  const values = data.amplitude
  const width = 720
  const height = 180
  const points = values
    .map((value, index) => {
      const x = (index / Math.max(values.length - 1, 1)) * width
      const y = height / 2 - value * 70
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  return (
    <div>
      <svg className="line-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="波形分析">
        <line x1="0" y1={height / 2} x2={width} y2={height / 2} />
        <polyline points={points} />
      </svg>
      <p className="muted">{data.description}</p>
    </div>
  )
}
