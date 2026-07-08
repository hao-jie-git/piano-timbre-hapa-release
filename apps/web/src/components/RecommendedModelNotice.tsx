import type { ModelInfo } from '../types'
import { StatusBadge } from './StatusBadge'

export function RecommendedModelNotice({ model }: { model?: ModelInfo }) {
  if (!model) return <p className="muted">正在读取后端推荐模型。</p>
  return (
    <div className="recommended-notice">
      <div>
        <strong>推荐模型：{model.display_name}</strong>
        <p>{model.usage}</p>
      </div>
      <StatusBadge status={model.available ? 'available' : 'failed'} label={model.available ? '可用' : '不可用'} />
    </div>
  )
}
