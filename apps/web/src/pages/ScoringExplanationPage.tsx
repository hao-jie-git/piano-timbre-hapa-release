import type { AnalysisResult } from '../types'
import { Card } from '../components/Card'
import { ExplanationCard } from '../components/ExplanationCard'
import { TimbreScorePanel } from '../components/TimbreScorePanel'
import { TimbreScoreRadar } from '../components/TimbreScoreRadar'
import { Top3ProbabilityBars } from '../components/Top3ProbabilityBars'

export function ScoringExplanationPage({ result }: { result?: AnalysisResult }) {
  return (
    <div className="page">
      <header className="page-header">
        <span className="eyebrow">音色评分与解释</span>
        <h1>评分来自训练集主观评分表和模型类别概率加权。</h1>
      </header>
      {!result ? (
        <Card>
          <p className="muted">请先在单音频分析页完成一次分析。</p>
        </Card>
      ) : (
        <>
          <div className="grid two">
            <Card title="Top3 候选"><Top3ProbabilityBars top3={result.top3} /></Card>
            <Card title="四维评分"><TimbreScorePanel scores={result.scores} /><TimbreScoreRadar scores={result.scores} /></Card>
          </div>
          <ExplanationCard explanation={result.explanation} disclaimer={result.disclaimer} />
          {result.top1.probability < 0.5 ? <p className="warning-text">当前置信度较低，建议结合 Top3 候选和频谱图判断。</p> : null}
        </>
      )}
    </div>
  )
}
