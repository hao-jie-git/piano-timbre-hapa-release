import type { AnalysisResult } from '../types'
import { Card } from './Card'

export function ModelPairComparisonForSample({ result }: { result?: AnalysisResult }) {
  if (!result) return <p className="muted">完成一次分析后可查看当前样本的模型解释信息。</p>
  return (
    <Card title="当前样本结果差异">
      <p>当前 ResNet 结果为 {result.top1.class_name}，置信度 {(result.top1.probability * 100).toFixed(1)}%。</p>
      <p className="muted">若 HAPA 模型可用，可在后续补充同一样本的 HAPA 结果。当前页面不展示消融或大规模模型对比。</p>
    </Card>
  )
}
