import type { ProcessingStep } from '../types'
import { StatusBadge } from './StatusBadge'

export function StepIndicator({ steps }: { steps: ProcessingStep[] }) {
  if (!steps.length) return <p className="muted">暂无处理步骤。</p>
  return (
    <ol className="step-indicator">
      {steps.map((step) => (
        <li key={step.name}>
          <div>
            <strong>{step.name}</strong>
            <p>{step.message}</p>
          </div>
          <StatusBadge status={step.status} label={step.status === 'success' ? '完成' : step.status === 'warning' ? '提示' : '失败'} />
        </li>
      ))}
    </ol>
  )
}
