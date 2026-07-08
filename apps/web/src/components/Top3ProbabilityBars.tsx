import type { TopKItem } from '../types'

export function Top3ProbabilityBars({ top3 }: { top3: TopKItem[] }) {
  return (
    <div className="prob-bars">
      {top3.map((item) => (
        <div key={item.class_id} className="prob-row">
          <span>{item.class_name}</span>
          <div className="prob-track">
            <div className="prob-fill" style={{ width: `${Math.max(item.probability * 100, 2)}%` }} />
          </div>
          <strong>{(item.probability * 100).toFixed(1)}%</strong>
        </div>
      ))}
    </div>
  )
}
