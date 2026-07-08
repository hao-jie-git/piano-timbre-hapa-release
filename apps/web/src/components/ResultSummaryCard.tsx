import type { AnalysisResult } from '../types'
import { Card } from './Card'
import { ConfidenceBadge } from './ConfidenceBadge'

export function ResultSummaryCard({ result }: { result: AnalysisResult }) {
  return (
    <Card title="结果摘要">
      <div className="result-summary">
        <div>
          <span className="eyebrow">预测类别</span>
          <strong className="big-result">{result.top1.class_name}</strong>
        </div>
        <ConfidenceBadge confidence={result.top1.probability} />
        <div>
          <span className="eyebrow">有效切片</span>
          <strong>{result.effective_slice_count} / {result.total_slice_count}</strong>
        </div>
        <div>
          <span className="eyebrow">分析耗时</span>
          <strong>{result.elapsed_ms.toFixed(0)} ms</strong>
        </div>
      </div>
    </Card>
  )
}
