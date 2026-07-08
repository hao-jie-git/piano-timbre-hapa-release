import type { ModelInfo } from '../types'
import { Button } from '../components/Button'
import { Card } from '../components/Card'
import { FeatureCards } from '../components/FeatureCards'
import { HeroPianoMotion } from '../components/HeroPianoMotion'
import { QuickStartGuide } from '../components/QuickStartGuide'
import { RecommendedModelNotice } from '../components/RecommendedModelNotice'

export function HomePage({ recommended, onStart, onHistory }: { recommended?: ModelInfo; onStart: () => void; onHistory: () => void }) {
  return (
    <div className="page">
      <section className="hero-section">
        <div>
          <span className="eyebrow">钢琴音色智能分析平台</span>
          <h1>上传一段钢琴音频，查看识别、评分和解释。</h1>
          <p className="lead">系统使用已训练模型分析钢琴音色，输出 Top3 候选、频谱过程、音色评分和用户报告。</p>
          <div className="row">
            <Button type="button" onClick={onStart}>开始分析</Button>
            <Button type="button" variant="secondary" onClick={onHistory}>查看历史</Button>
          </div>
        </div>
        <HeroPianoMotion />
      </section>
      <QuickStartGuide />
      <Card>
        <RecommendedModelNotice model={recommended} />
      </Card>
      <FeatureCards />
    </div>
  )
}
