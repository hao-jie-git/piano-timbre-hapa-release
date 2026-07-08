import type { ModelInfo } from '../types'
import { Card } from './Card'

export function HapaExplanationPanel({ model }: { model?: ModelInfo }) {
  return (
    <Card title="HAPA 高级解释">
      <p>HAPA 用于观察谐波感知和音区相关解释，不默认声明一定比 ResNet 更准确。</p>
      {model && !model.available ? <p className="warning-text">高级分析不可用：{model.unavailable_reason}</p> : null}
    </Card>
  )
}
