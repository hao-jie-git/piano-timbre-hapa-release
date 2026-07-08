import type { ProcessingStep } from '../types'
import { StepIndicator } from './StepIndicator'

export function ProcessingStepper({ steps }: { steps: ProcessingStep[] }) {
  const fallback: ProcessingStep[] = [
    { name: '读取音频', status: 'pending', message: '上传后开始读取音频。' },
    { name: '生成 Mel', status: 'pending', message: '分析时生成模型输入。' },
    { name: '模型推理', status: 'pending', message: '等待点击开始分析。' },
    { name: '聚合结果', status: 'pending', message: '汇总切片预测。' },
  ]
  return <StepIndicator steps={steps.length ? steps : fallback} />
}
