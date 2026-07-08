import type { SlicePrediction } from '../types'

export function SlicePredictionTable({ slices, onSelect }: { slices: SlicePrediction[]; onSelect: (slice: SlicePrediction) => void }) {
  if (!slices.length) return <p className="muted">暂无切片预测。</p>
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>切片</th>
            <th>时间</th>
            <th>Top1</th>
            <th>置信度</th>
            <th>参与聚合</th>
          </tr>
        </thead>
        <tbody>
          {slices.slice(0, 120).map((slice) => (
            <tr key={slice.slice_index} onClick={() => onSelect(slice)}>
              <td>{slice.slice_index}</td>
              <td>{slice.start_time.toFixed(2)} - {slice.end_time.toFixed(2)}</td>
              <td>{slice.top1.class_name}</td>
              <td>{(slice.top1.probability * 100).toFixed(1)}%</td>
              <td>{slice.used_for_aggregation ? '是' : '否'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
