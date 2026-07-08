import type { SlicePrediction } from '../types'

export function SliceTimeline({ slices, onSelect }: { slices: SlicePrediction[]; onSelect: (slice: SlicePrediction) => void }) {
  if (!slices.length) return <p className="muted">暂无切片时间轴。</p>
  return (
    <div className="slice-timeline">
      {slices.map((slice) => (
        <button
          key={slice.slice_index}
          type="button"
          title={`${slice.top1.class_name} ${(slice.top1.probability * 100).toFixed(1)}%`}
          style={{ opacity: 0.35 + slice.top1.probability * 0.65 }}
          onClick={() => onSelect(slice)}
        />
      ))}
    </div>
  )
}
