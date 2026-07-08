import type { VisualizationData } from '../../types'

function Heatmap({ values }: { values: number[][] }) {
  const flat = values.flat()
  const min = Math.min(...flat)
  const max = Math.max(...flat)
  return (
    <div className="heatmap" style={{ gridTemplateColumns: `repeat(${values[0]?.length ?? 1}, 1fr)` }}>
      {values.flatMap((row, rowIndex) =>
        row.map((value, colIndex) => {
          const t = (value - min) / Math.max(max - min, 1e-8)
          const shade = Math.round(238 - t * 90)
          return <span key={`${rowIndex}-${colIndex}`} style={{ background: `rgb(${shade}, ${shade - 5}, ${shade - 14})` }} />
        }),
      )}
    </div>
  )
}

export function SpectrogramChart({ data, title }: { data?: VisualizationData; title: string }) {
  if (!data?.values?.length) return <p className="muted">暂无{title}数据。</p>
  return (
    <div>
      <Heatmap values={data.values} />
      <p className="muted">{data.description}</p>
    </div>
  )
}
