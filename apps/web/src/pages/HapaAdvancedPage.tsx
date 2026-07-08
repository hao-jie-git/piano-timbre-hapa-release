import { useEffect, useState } from 'react'
import { fetchHarmonicView } from '../api/hapa'
import { Card } from '../components/Card'
import { HapaExplanationPanel } from '../components/HapaExplanationPanel'
import { HarmonicMaskViewer } from '../components/HarmonicMaskViewer'
import { ModelPairComparisonForSample } from '../components/ModelPairComparisonForSample'
import type { AnalysisResult, ModelInfo, VisualizationData } from '../types'

export function HapaAdvancedPage({ result, models }: { result?: AnalysisResult; models: ModelInfo[] }) {
  const hapa =
    models.find((model) => model.model_id === 'hapa_best') ??
    models.find((model) => model.model_type === 'hapa' || model.model_type === 'hapa_ensemble')
  const [harmonic, setHarmonic] = useState<VisualizationData>()

  useEffect(() => {
    if (!result?.session_id) return
    void fetchHarmonicView(result.session_id).then(setHarmonic).catch(() => setHarmonic(undefined))
  }, [result?.session_id])

  return (
    <div className="page">
      <header className="page-header">
        <span className="eyebrow">HAPA 高级分析</span>
        <h1>观察谐波注意力、音区估计和当前样本解释。</h1>
      </header>
      <HapaExplanationPanel model={hapa} />
      {!result ? (
        <Card><p className="muted">请先完成一次单音频分析。</p></Card>
      ) : (
        <>
          <Card title="音区判断">
            <p>{result.zone.zone_label}，置信度 {(result.zone.confidence * 100).toFixed(1)}%。</p>
            <p className="muted">{result.zone.note}</p>
          </Card>
          <Card title="谐波可视化">
            <HarmonicMaskViewer data={harmonic} />
          </Card>
          <ModelPairComparisonForSample result={result} />
        </>
      )}
    </div>
  )
}
