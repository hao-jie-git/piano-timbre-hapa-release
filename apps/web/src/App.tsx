import { useEffect, useState } from 'react'
import { fetchModels, fetchRecommendedModel } from './api/models'
import { AppShell, type PageKey } from './components/AppShell'
import { BatchAnalysisPage } from './pages/BatchAnalysisPage'
import { HapaAdvancedPage } from './pages/HapaAdvancedPage'
import { HistoryReportsPage } from './pages/HistoryReportsPage'
import { HomePage } from './pages/HomePage'
import { ModelStatusPage } from './pages/ModelStatusPage'
import { ScoringExplanationPage } from './pages/ScoringExplanationPage'
import { SingleAudioAnalysisPage } from './pages/SingleAudioAnalysisPage'
import type { AnalysisResult, ModelInfo } from './types'

function App() {
  const [page, setPage] = useState<PageKey>('home')
  const [models, setModels] = useState<ModelInfo[]>([])
  const [recommended, setRecommended] = useState<ModelInfo>()
  const [selectedModel, setSelectedModel] = useState('')
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult>()
  const [loadError, setLoadError] = useState('')

  useEffect(() => {
    void fetchModels()
      .then((data) => {
        setModels(data.models)
        const recommendedModel =
          data.models.find((model) => model.recommended && model.available) ??
          data.models.find((model) => model.available) ??
          data.models[0]
        if (recommendedModel) setSelectedModel(recommendedModel.model_id)
      })
      .catch((exc) => setLoadError(exc instanceof Error ? exc.message : '模型列表读取失败'))
    void fetchRecommendedModel().then((data) => setRecommended(data.model)).catch(() => undefined)
  }, [])

  return (
    <AppShell activePage={page} onNavigate={setPage}>
      {loadError ? <p className="warning-text">{loadError}</p> : null}
      {page === 'home' ? <HomePage recommended={recommended} onStart={() => setPage('single')} onHistory={() => setPage('history')} /> : null}
      {page === 'single' ? (
        <SingleAudioAnalysisPage
          models={models}
          selectedModel={selectedModel}
          onModelChange={setSelectedModel}
          result={analysisResult}
          onResult={setAnalysisResult}
        />
      ) : null}
      {page === 'score' ? <ScoringExplanationPage result={analysisResult} /> : null}
      {page === 'hapa' ? <HapaAdvancedPage result={analysisResult} models={models} /> : null}
      {page === 'batch' ? <BatchAnalysisPage models={models} selectedModel={selectedModel} onModelChange={setSelectedModel} /> : null}
      {page === 'history' ? <HistoryReportsPage /> : null}
      {page === 'models' ? <ModelStatusPage models={models} /> : null}
    </AppShell>
  )
}

export default App
