import type { AnalysisMode } from '../state/analysisStore'

export type AnalysisConfig = {
  analysis_mode: AnalysisMode
  aggregation_method: string
  confidence_threshold: number
  device: string
}

export function AnalysisConfigPanel({ value, onChange }: { value: AnalysisConfig; onChange: (value: AnalysisConfig) => void }) {
  return (
    <div className="config-panel">
      <label className="field">
        <span>分析模式</span>
        <select value={value.analysis_mode} onChange={(event) => onChange({ ...value, analysis_mode: event.target.value as AnalysisMode })}>
          <option value="quick">快速分析</option>
          <option value="standard">标准分析</option>
          <option value="fine">精细分析</option>
        </select>
        <small>
          快速：较短窗口、较少重叠，速度优先。标准：中等窗口和重叠，默认平衡稳定性。精细：长窗口和高重叠，耗时更久但切片判断更细。
        </small>
      </label>
      <details>
        <summary>高级设置</summary>
        <label className="field">
          <span>聚合方式</span>
          <select value={value.aggregation_method} onChange={(event) => onChange({ ...value, aggregation_method: event.target.value })}>
            <option value="confidence_weighted">置信度加权</option>
            <option value="average">平均概率</option>
            <option value="filtered_average">过滤后平均</option>
          </select>
        </label>
        <label className="field">
          <span>低置信度阈值 {value.confidence_threshold.toFixed(2)}</span>
          <input
            type="range"
            min="0"
            max="0.9"
            step="0.05"
            value={value.confidence_threshold}
            onChange={(event) => onChange({ ...value, confidence_threshold: Number(event.target.value) })}
          />
        </label>
        <label className="field">
          <span>设备</span>
          <select value={value.device} onChange={(event) => onChange({ ...value, device: event.target.value })}>
            <option value="auto">自动</option>
            <option value="cuda">GPU</option>
            <option value="cpu">CPU</option>
          </select>
        </label>
      </details>
    </div>
  )
}
