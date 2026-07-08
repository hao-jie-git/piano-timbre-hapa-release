import type { ModelInfo } from '../types'
import { Card } from './Card'
import { StatusBadge } from './StatusBadge'

export function ModelCard({ model }: { model: ModelInfo }) {
  return (
    <Card className="model-card">
      <div className="row between">
        <div>
          <h3>{model.display_name}</h3>
          <p className="muted">{model.usage}</p>
        </div>
        <StatusBadge status={model.available ? 'available' : 'failed'} label={model.available ? '可用' : '不可用'} />
      </div>
      <p>{model.note}</p>
      {!model.available ? <p className="warning-text">{model.unavailable_reason}</p> : null}
      {model.recommended ? <span className="pill">推荐</span> : null}
    </Card>
  )
}
