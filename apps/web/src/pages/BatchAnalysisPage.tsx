import { useState } from 'react'
import { analyzeBatch } from '../api/batch'
import { BatchResultTable } from '../components/BatchResultTable'
import { BatchUploadPanel } from '../components/BatchUploadPanel'
import { Button } from '../components/Button'
import { Card } from '../components/Card'
import { ExportButtons } from '../components/ExportButtons'
import { ModelSelector } from '../components/ModelSelector'
import type { ModelInfo } from '../types'

export function BatchAnalysisPage({ models, selectedModel, onModelChange }: { models: ModelInfo[]; selectedModel: string; onModelChange: (id: string) => void }) {
  const [files, setFiles] = useState<File[]>([])
  const [rows, setRows] = useState<Record<string, unknown>[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function run() {
    setBusy(true)
    setError('')
    try {
      const result = await analyzeBatch(files, selectedModel, 'standard')
      setRows(result.rows)
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : '批量分析失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <header className="page-header">
        <span className="eyebrow">批量分析</span>
        <h1>一次上传多个音频，逐个输出识别、评分和状态。</h1>
      </header>
      <Card title="批量设置">
        <BatchUploadPanel onFiles={setFiles} />
        <p className="muted">已选择 {files.length} 个文件。</p>
        <ModelSelector models={models} value={selectedModel} onChange={onModelChange} />
        <div className="row">
          <Button type="button" disabled={!files.length || busy} onClick={() => void run()}>{busy ? '处理中' : '开始批量分析'}</Button>
          <ExportButtons rows={rows} />
        </div>
        {error ? <p className="warning-text">{error}</p> : null}
      </Card>
      <Card title="批量结果"><BatchResultTable rows={rows} /></Card>
    </div>
  )
}
