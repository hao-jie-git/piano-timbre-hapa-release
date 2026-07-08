import type { TimbreScores } from '../types'

const labels = [
  ['bass_score', '低音'],
  ['mid_score', '中音'],
  ['treble_score', '高音'],
  ['avg_score', '平均'],
] as const

export function TimbreScorePanel({ scores }: { scores: TimbreScores }) {
  return (
    <div className="score-panel">
      {labels.map(([key, label]) => (
        <div key={key}>
          <span>{label}</span>
          <strong>{scores[key].toFixed(2)}</strong>
        </div>
      ))}
    </div>
  )
}
