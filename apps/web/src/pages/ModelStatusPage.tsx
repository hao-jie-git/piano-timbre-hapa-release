import type { ModelInfo } from '../types'
import { ModelCard } from '../components/ModelCard'

export function ModelStatusPage({ models }: { models: ModelInfo[] }) {
  return (
    <div className="page">
      <header className="page-header">
        <span className="eyebrow">模型状态</span>
        <h1>模型路径、配置和可用性由后端注册表检查。</h1>
      </header>
      <div className="model-grid">
        {models.map((model) => <ModelCard key={model.model_id} model={model} />)}
      </div>
    </div>
  )
}
