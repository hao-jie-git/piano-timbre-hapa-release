import { useEffect, useState } from 'react'
import { fetchHistory, generateReport, reportDownloadUrl } from '../api/history'
import { Card } from '../components/Card'
import { HistoryTable } from '../components/HistoryTable'
import { ReportPreview } from '../components/ReportPreview'
import type { HistoryRecord } from '../types'

export function HistoryReportsPage() {
  const [records, setRecords] = useState<HistoryRecord[]>([])
  const [selected, setSelected] = useState<HistoryRecord>()
  const [downloadUrl, setDownloadUrl] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    void fetchHistory().then((data) => setRecords(data.records)).catch((exc) => setError(exc instanceof Error ? exc.message : '读取历史失败'))
  }, [])

  async function handleReport(record: HistoryRecord) {
    setSelected(record)
    setError('')
    try {
      await generateReport(record.record_id)
      setDownloadUrl(reportDownloadUrl(record.record_id))
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : '报告生成失败')
    }
  }

  return (
    <div className="page">
      <header className="page-header">
        <span className="eyebrow">历史记录与报告</span>
        <h1>查看分析记录，生成并下载 HTML 报告。</h1>
      </header>
      {error ? <p className="warning-text">{error}</p> : null}
      <div className="grid two">
        <Card title="历史记录"><HistoryTable records={records} onReport={(record) => void handleReport(record)} /></Card>
        <Card title="报告预览"><ReportPreview record={selected} downloadUrl={downloadUrl} /></Card>
      </div>
    </div>
  )
}
