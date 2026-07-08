import { useEffect, useState } from 'react'
import { analyzeSingle } from '../api/analyze'
import { fetchVisualization } from '../api/visualization'
import { AnalysisConfigPanel, type AnalysisConfig } from '../components/AnalysisConfigPanel'
import { AudioUploadPanel } from '../components/AudioUploadPanel'
import { Button } from '../components/Button'
import { Card } from '../components/Card'
import { MelSpectrogramChart } from '../components/charts/MelSpectrogramChart'
import { MfccHeatmap } from '../components/charts/MfccHeatmap'
import { SpectrogramChart } from '../components/charts/SpectrogramChart'
import { WaveformChart } from '../components/charts/WaveformChart'
import { ExplanationCard } from '../components/ExplanationCard'
import { ModelSelector } from '../components/ModelSelector'
import { ProcessingStepper } from '../components/ProcessingStepper'
import { ResultSummaryCard } from '../components/ResultSummaryCard'
import { SliceDetailDrawer } from '../components/SliceDetailDrawer'
import { SlicePredictionTable } from '../components/SlicePredictionTable'
import { SliceTimeline } from '../components/SliceTimeline'
import { TimbreScorePanel } from '../components/TimbreScorePanel'
import { TimbreScoreRadar } from '../components/TimbreScoreRadar'
import { Top3ProbabilityBars } from '../components/Top3ProbabilityBars'
import { defaultAnalysisConfig } from '../state/analysisStore'
import type { AnalysisResult, AudioInfo, ModelInfo, ProcessingStep, SlicePrediction, VisualizationData } from '../types'

export function SingleAudioAnalysisPage({
  models,
  selectedModel,
  onModelChange,
  result,
  onResult,
}: {
  models: ModelInfo[]
  selectedModel: string
  onModelChange: (id: string) => void
  result?: AnalysisResult
  onResult: (result: AnalysisResult) => void
}) {
  const [audioInfo, setAudioInfo] = useState<AudioInfo>()
  const [steps, setSteps] = useState<ProcessingStep[]>([])
  const [config, setConfig] = useState<AnalysisConfig>(defaultAnalysisConfig)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [selectedSlice, setSelectedSlice] = useState<SlicePrediction>()
  const [visuals, setVisuals] = useState<Record<string, VisualizationData>>({})

  useEffect(() => {
    if (!audioInfo?.session_id) return
    void Promise.all([
      fetchVisualization(audioInfo.session_id, 'waveform'),
      fetchVisualization(audioInfo.session_id, 'stft'),
      fetchVisualization(audioInfo.session_id, 'mel'),
      fetchVisualization(audioInfo.session_id, 'mfcc'),
    ]).then(([waveform, stft, mel, mfcc]) => setVisuals({ waveform, stft, mel, mfcc }))
  }, [audioInfo?.session_id])

  async function runAnalysis() {
    if (!audioInfo) {
      setError('请先上传音频。')
      return
    }
    setBusy(true)
    setError('')
    try {
      const next = await analyzeSingle({
        session_id: audioInfo.session_id,
        model_id: selectedModel,
        analysis_mode: config.analysis_mode,
        aggregation_method: config.aggregation_method,
        confidence_threshold: config.confidence_threshold,
        device: config.device,
      })
      onResult(next)
      setSelectedSlice(next.slices[0])
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : '分析失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <header className="page-header">
        <span className="eyebrow">单音频分析</span>
        <h1>上传、预处理、推理和解释在一个页面完成。</h1>
      </header>
      <div className="grid two">
        <Card title="上传与配置">
          <AudioUploadPanel
            onUploaded={(upload) => {
              setAudioInfo(upload.audio_info)
              setSteps(upload.steps)
            }}
          />
          {audioInfo ? (
            <div className="info-list">
              <span>文件 {audioInfo.file_name}</span>
              <span>时长 {audioInfo.duration_seconds.toFixed(2)} 秒</span>
              <span>采样率 {audioInfo.sample_rate} Hz</span>
              <span>RMS {audioInfo.rms.toFixed(4)}</span>
            </div>
          ) : null}
          <ModelSelector models={models} value={selectedModel} onChange={onModelChange} />
          <AnalysisConfigPanel value={config} onChange={setConfig} />
          <Button type="button" disabled={busy || !audioInfo} onClick={() => void runAnalysis()}>
            {busy ? '正在分析' : '开始分析'}
          </Button>
          {error ? <p className="warning-text">{error}</p> : null}
        </Card>
        <Card title="处理流程">
          <ProcessingStepper steps={steps} />
        </Card>
      </div>

      <Card title="音频过程可视化">
        <div className="grid two">
          <div><h3>波形分析</h3><WaveformChart data={visuals.waveform} /></div>
          <div><h3>STFT 频谱</h3><SpectrogramChart data={visuals.stft} title="STFT 频谱" /></div>
          <div><h3>Mel 频谱</h3><MelSpectrogramChart data={visuals.mel} /></div>
          <div><h3>MFCC 热力图</h3><MfccHeatmap data={visuals.mfcc} /></div>
        </div>
      </Card>

      {result ? (
        <>
          <ResultSummaryCard result={result} />
          <Card title="实际使用模型">
            <p>{result.model.display_name}</p>
            <p className="muted">当前模型：{String(result.analysis_config.effective_model_id)}</p>
            {result.analysis_config.classification_note ? (
              <p className="muted">{String(result.analysis_config.classification_note)}</p>
            ) : null}
          </Card>
          <div className="grid two">
            <Card title="Top3 概率"><Top3ProbabilityBars top3={result.top3} /></Card>
            <Card title="音色评分"><TimbreScorePanel scores={result.scores} /><TimbreScoreRadar scores={result.scores} /></Card>
          </div>
          <ExplanationCard explanation={result.explanation} disclaimer={result.disclaimer} />
          <Card title="切片识别时间轴">
            <SliceTimeline slices={result.slices} onSelect={setSelectedSlice} />
            <div className="grid two">
              <SlicePredictionTable slices={result.slices} onSelect={setSelectedSlice} />
              <SliceDetailDrawer slice={selectedSlice} />
            </div>
          </Card>
        </>
      ) : null}
    </div>
  )
}
