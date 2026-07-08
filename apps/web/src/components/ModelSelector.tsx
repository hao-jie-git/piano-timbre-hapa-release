import type { ModelInfo } from '../types'

export function ModelSelector({ models, value, onChange }: { models: ModelInfo[]; value: string; onChange: (id: string) => void }) {
  return (
    <label className="field">
      <span>选择模型</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {models.map((model) => (
          <option key={model.model_id} value={model.model_id} disabled={!model.available}>
            {model.display_name} {model.available ? '' : '不可用'}
          </option>
        ))}
      </select>
      <small>连续乐曲模型对上传录音做 onset 音符切分 + 滑窗后加权投票，适合连续演奏；DSP 直接读取原始音频；ResNet 使用与数据集一致的 viridis Mel 图；HAPA 使用估计音高生成 harmonic input。</small>
    </label>
  )
}
