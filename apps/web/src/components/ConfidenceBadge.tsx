export function ConfidenceBadge({ confidence }: { confidence: number }) {
  const level = confidence >= 0.8 ? '高置信度' : confidence >= 0.5 ? '中等置信度' : '低置信度'
  const status = confidence >= 0.8 ? 'success' : confidence >= 0.5 ? 'warning' : 'failed'
  return <span className={`confidence confidence-${status}`}>{level} {Math.round(confidence * 100)}%</span>
}
