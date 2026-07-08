import type { TimbreScores } from '../types'

export function TimbreScoreRadar({ scores }: { scores: TimbreScores }) {
  const values = [scores.bass_score, scores.mid_score, scores.treble_score, scores.avg_score]
  const points = values
    .map((value, index) => {
      const angle = -Math.PI / 2 + (index * Math.PI * 2) / values.length
      const radius = Math.min(value / 5, 1) * 70
      return `${100 + Math.cos(angle) * radius},${100 + Math.sin(angle) * radius}`
    })
    .join(' ')
  return (
    <svg className="radar" viewBox="0 0 200 200" role="img" aria-label="音色评分雷达图">
      <circle cx="100" cy="100" r="70" />
      <circle cx="100" cy="100" r="40" />
      <polygon points={points} />
      <text x="98" y="20">低</text>
      <text x="170" y="104">中</text>
      <text x="98" y="188">高</text>
      <text x="16" y="104">均</text>
    </svg>
  )
}
