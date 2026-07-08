import type { SlicePrediction } from '../types'
import { Top3ProbabilityBars } from './Top3ProbabilityBars'

export function SliceDetailDrawer({ slice }: { slice?: SlicePrediction }) {
  if (!slice) return <p className="muted">点击切片查看详情。</p>
  return (
    <aside className="slice-detail">
      <h3>切片 {slice.slice_index}</h3>
      <p>{slice.start_time.toFixed(2)} 秒至 {slice.end_time.toFixed(2)} 秒</p>
      <Top3ProbabilityBars top3={slice.top3} />
      <p className="muted">{slice.used_for_aggregation ? '该切片参与了音频级聚合。' : '该切片低于阈值，未参与聚合。'}</p>
    </aside>
  )
}
